# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from contextlib import closing
from dataclasses import replace
from importlib.metadata import version
from types import SimpleNamespace

import diffusers
import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DiffusionPipeline
from safetensors.torch import save_file
from transformers import BertConfig, BertModel, BertTokenizer, CLIPImageProcessor
from vllm.config import VllmConfig

from tests.diffusion.weight_management.fakes import CPUOffloader, make_startup_context
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader import construct
from vllm_omni.diffusion.models.diffusers_adapter import DiffusersAdapterPipeline
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_utils import BasePipelineUtils
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.weight_management.errors import ConstructionError, PreflightError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.rules import RuleTable
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class TinyDiffusersPipeline(DiffusionPipeline):
    _optional_components = ["optional"]

    def __init__(
        self,
        transformer,
        vae,
        text_encoder,
        tokenizer,
        scheduler,
        feature_extractor,
        settings,
        optional=None,
        offset=0.0,
        constructor_offsets=(),
    ):
        super().__init__()
        self.register_modules(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            feature_extractor=feature_extractor,
            settings=settings,
            optional=optional,
        )
        self.register_to_config(offset=offset, constructor_offsets=constructor_offsets)

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def enable_vae_tiling(self):
        self.vae.enable_tiling()

    def to(self, *args, **kwargs):
        raise AssertionError("structure-only pipeline must not move devices")

    def enable_sequential_cpu_offload(self, *args, **kwargs):
        raise AssertionError("Diffusers must not own unified offload")

    enable_model_cpu_offload = enable_sequential_cpu_offload

    def __call__(self, prompt, gain=1.0, output_type=None, generator=None):
        tokens = self.tokenizer(prompt, return_tensors="pt")
        hidden = self.text_encoder(**tokens).last_hidden_state
        latent = hidden.mean(dim=1)[:, :2].reshape(1, 2, 1, 1).expand(1, 2, 2, 2)
        return SimpleNamespace(images=self.vae.decode(latent.to(self.vae.dtype)).sample * gain + self.config.offset)


class OverridePipeline(TinyDiffusersPipeline):
    pass


class LoadHooks(BasePipelineUtils):
    def resolve_pipeline_class(self, od_config, configured_pipeline_class):
        return OverridePipeline if od_config.additional_config.get("fixture_override") else configured_pipeline_class

    def update_load_kwargs(self, od_config, load_kwargs):
        load_kwargs.update(offset=0.25, ignored_constructor_option="ignored")

    def apply_post_load_updates(self, pipeline, od_config):
        pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config, clip_sample=False)
        pipeline.post_load_applied = True


def config_for(root, **kwargs):
    config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.float32,
        model_class_name="DiffusersAdapterPipeline",
        diffusion_load_format="diffusers",
        diffusers_pipeline_cls=DiffusionPipeline,
        cache_backend="none",
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, sequence_parallel_size=1),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
        output_type="pt",
    )
    for name, value in kwargs.items():
        setattr(config, name, value)
    return config


def loader_for(config, policy=None):
    return UnifiedLoader(
        replace(
            make_startup_context(), od_config=config, vllm_config=VllmConfig(), load_format="diffusers", policy=policy
        )
    )


@pytest.fixture
def local_pipeline(tmp_path, monkeypatch):
    torch.manual_seed(19)
    vae = AutoencoderKL(block_out_channels=(8,), latent_channels=2, norm_num_groups=4, sample_size=4)
    for name in ("transformer", "vae"):
        vae.save_pretrained(tmp_path / name)
    encoder = BertModel(
        BertConfig(vocab_size=7, hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1)
    )
    encoder.save_pretrained(tmp_path / "text_encoder")
    BertTokenizer(
        vocab={
            token: index for index, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"])
        }
    ).save_pretrained(tmp_path / "tokenizer")
    DDIMScheduler(num_train_timesteps=10).save_pretrained(tmp_path / "scheduler")
    CLIPImageProcessor(size={"shortest_edge": 4}, crop_size={"height": 4, "width": 4}).save_pretrained(
        tmp_path / "feature_extractor"
    )
    BertConfig(hidden_size=8).save_pretrained(tmp_path / "settings")
    index = {
        "_class_name": "TinyDiffusersPipeline",
        "_diffusers_version": version("diffusers"),
        "offset": 0.125,
        "constructor_offsets": [0.125, 0.375],
        "optional": [None, None],
    }
    index.update(
        {
            name: [library, cls]
            for name, library, cls in [
                ("transformer", "diffusers", "AutoencoderKL"),
                ("vae", "diffusers", "AutoencoderKL"),
                ("text_encoder", "transformers", "BertModel"),
                ("tokenizer", "transformers", "BertTokenizer"),
                ("scheduler", "diffusers", "DDIMScheduler"),
                ("feature_extractor", "transformers", "CLIPImageProcessor"),
                ("settings", "transformers", "BertConfig"),
            ]
        }
    )
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    monkeypatch.setattr(diffusers, "TinyDiffusersPipeline", TinyDiffusersPipeline, raising=False)

    def table(cls):
        library = cls.__module__.partition(".")[0]
        return RuleTable(f"{library}.{cls.__name__}", 1, {library: version(library)})

    monkeypatch.setattr(construct, "_rule_for", table)
    return tmp_path


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_actual_pipeline_full_loader_bytes_and_forward(local_pipeline, monkeypatch, unified, host, override):
    root = local_pipeline
    reference = TinyDiffusersPipeline(
        transformer=AutoencoderKL.from_pretrained(root / "transformer"),
        vae=AutoencoderKL.from_pretrained(root / "vae"),
        text_encoder=BertModel.from_pretrained(root / "text_encoder"),
        tokenizer=BertTokenizer.from_pretrained(root / "tokenizer"),
        scheduler=DDIMScheduler.from_pretrained(root / "scheduler"),
        feature_extractor=CLIPImageProcessor.from_pretrained(root / "feature_extractor"),
        settings=BertConfig.from_pretrained(root / "settings"),
        offset=0.25,
    )
    import vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter as adapter_module
    import vllm_omni.diffusion.models.diffusers_adapter.pipeline_utils as utils

    monkeypatch.setattr(utils, "get_pipeline_utils_for_config", lambda config: LoadHooks())
    monkeypatch.setattr(adapter_module, "get_pipeline_utils_for_config", lambda config: LoadHooks())
    config = config_for(
        root,
        additional_config={"fixture_override": override},
        diffusers_call_kwargs={"gain": 0.75, "ignored_call_option": True},
        vae_use_slicing=True,
        vae_use_tiling=True,
    )
    loader = loader_for(config)
    try:
        model, catalog = loader.build_structure()
        pipeline = model._pipeline
        assert type(pipeline) is (OverridePipeline if override else TinyDiffusersPipeline)
        assert pipeline.config.offset == 0.25
        assert pipeline.config.constructor_offsets == [0.125, 0.375]
        assert pipeline.post_load_applied and not pipeline.scheduler.config.clip_sample
        assert pipeline.optional is None
        assert pipeline.vae.use_slicing and pipeline.vae.use_tiling
        assert {name: entry.decl.role for name, entry in catalog.entries.items()} == {
            "transformer": "dit",
            "vae": "vae",
            "text_encoder": "text_encoder",
        }
        catalog.require_complete()
        for name, entry in catalog.entries.items():
            assert entry.roots == (f"_pipeline.{name}",)
            component = getattr(pipeline, name)
            assert all(parameter.is_meta for parameter in component.parameters())
            assert not component.training
        assert loader.context is not None and not loader.context.trap.violations
        preflight = loader.preflight(catalog, None)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names if host else ())
        loader.write(model, storage, Transaction(storage))
        final = loader.finalize(model, storage)
        assert {entry.name for entry in final.entries} == names
        loader.close()
        for name in catalog.entries:
            actual = getattr(pipeline, name).state_dict()
            expected = getattr(reference, name).state_dict()
            assert actual.keys() == expected.keys()
            for key, tensor in expected.items():
                torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0)
        request = OmniDiffusionRequest(
            prompt={"prompt": "hello world"},
            sampling_params=OmniDiffusionSamplingParams(
                output_type="pt", generator_device="cpu", num_outputs_per_prompt=1
            ),
            request_id="tiny-diffusers",
        )
        with torch.inference_mode():
            expected = reference("hello world", gain=0.75).images
            actual = model(DiffusionRequestBatch(requests=[request])).output
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        loader.close()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"diffusers_load_kwargs": {"quantization_config": None}}, "quantization_config"),
        ({"diffusers_load_kwargs": {"dduf_file": "weights.dduf"}}, "dduf_file"),
        ({"diffusers_load_kwargs": {"device_map": None}}, "device_map"),
        ({"quantization_config": object()}, "quantization"),
    ],
)
def test_unsupported_loading_kwargs_fail_before_metadata_or_model_allocation(
    tmp_path, monkeypatch, unified, options, error
):
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported options reached metadata loading")

    monkeypatch.setattr(DiffusionPipeline, "load_config", forbidden)
    loader = loader_for(config_for(tmp_path, **options))
    with pytest.raises(ConstructionError, match=error):
        loader.build_structure()
    loader.close()


@pytest.mark.parametrize("component", ["transformer", "transformer_2"])
def test_distill_adapter_uses_public_component_name(local_pipeline, unified, component):
    path = local_pipeline / "adapter.safetensors"
    projection = "encoder.mid_block.attentions.0.to_q"
    name = f"{component}.{projection}"
    a, b = torch.ones(1, 8), torch.ones(8, 1)
    save_file({f"{name}.lora_A.weight": a, f"{name}.lora_B.weight": b}, path)
    base = AutoencoderKL.from_pretrained(local_pipeline / "transformer").get_submodule(projection).weight
    loader = loader_for(config_for(local_pipeline, lora_path=str(path), lora_backend="distill"))
    try:
        if component == "transformer_2":
            with pytest.raises(PreflightError, match="no loaded"):
                loader.build_structure()
            return
        model, catalog = loader.build_structure()
        storage = Storage(loader.preflight(catalog, None).expected_manifest)
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        torch.testing.assert_close(model._pipeline.transformer.get_submodule(projection).weight, base + b @ a)
        torch.testing.assert_close(model._pipeline.vae.get_submodule(projection).weight, base)
    finally:
        loader.close()


def test_source_completeness_is_checked_before_writing(local_pipeline, unified):
    save_file({"missing_target": torch.ones(1)}, local_pipeline / "vae" / "diffusion_pytorch_model.safetensors")
    loader = loader_for(config_for(local_pipeline))
    try:
        _, catalog = loader.build_structure()
        with pytest.raises(PreflightError, match="required checkpoint key is missing"):
            loader.preflight(catalog, None)
    finally:
        loader.close()


class RolePipeline(DiffusionPipeline):
    def __init__(
        self,
        transformer,
        transformer_2,
        unet,
        prior,
        decoder,
        text_encoder,
        text_encoder_2,
        image_encoder,
        vae,
        vqvae,
        movq,
        custom,
    ):
        super().__init__()
        self.register_modules(
            transformer=transformer,
            transformer_2=transformer_2,
            unet=unet,
            prior=prior,
            decoder=decoder,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            image_encoder=image_encoder,
            vae=vae,
            vqvae=vqvae,
            movq=movq,
            custom=custom,
        )

    def __call__(self, prompt):
        return prompt


def test_component_roles_come_from_index_keys(local_pipeline, monkeypatch, unified):
    import shutil

    expected = {
        "transformer": "dit",
        "transformer_2": "dit",
        "unet": "dit",
        "prior": "dit",
        "decoder": "dit",
        "text_encoder": "text_encoder",
        "text_encoder_2": "text_encoder",
        "image_encoder": "image_encoder",
        "vae": "vae",
        "vqvae": "vae",
        "movq": "vae",
        "custom": "other",
    }
    index: dict[str, object] = {"_class_name": "RolePipeline"}
    for name in expected:
        source = "text_encoder" if name.startswith("text_encoder") or name == "image_encoder" else "vae"
        if not (local_pipeline / name).exists():
            shutil.copytree(local_pipeline / source, local_pipeline / name)
        index[name] = ["transformers", "BertModel"] if source == "text_encoder" else ["diffusers", "AutoencoderKL"]
    (local_pipeline / "model_index.json").write_text(json.dumps(index))
    monkeypatch.setattr(diffusers, "RolePipeline", RolePipeline, raising=False)
    loader = loader_for(config_for(local_pipeline))
    try:
        _, catalog = loader.build_structure()
        catalog.require_complete()
        assert {name: entry.decl.role for name, entry in catalog.entries.items()} == expected
        assert all(entry.roots == (f"_pipeline.{name}",) for name, entry in catalog.entries.items())
        preflight = loader.preflight(catalog, None)
        assert {entry.component for entry in preflight.expected_manifest.entries} == set(expected)
    finally:
        loader.close()


@pytest.mark.parametrize("mode", [WeightBackend.LEGACY, WeightBackend.UNIFIED])
def test_only_unified_relaxes_the_adapter_offload_guard(tmp_path, mode):
    config = config_for(tmp_path)
    config.diffusion_offload_config = object()
    owner = object()
    set_process_weight_backend(mode, owner=owner)
    try:
        if mode is WeightBackend.LEGACY:
            with pytest.raises(NotImplementedError, match="diffusion_offload_config"):
                DiffusersAdapterPipeline(od_config=config)
        else:
            DiffusersAdapterPipeline(od_config=config)
    finally:
        clear_process_weight_backend(owner=owner)


@pytest.mark.parametrize("kind", ["tp", "cfg", "sequence", "cache", "eager"])
def test_unified_keeps_other_adapter_restrictions(tmp_path, unified, kind):
    config = config_for(tmp_path)
    if kind == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif kind == "cfg":
        config.parallel_config.cfg_parallel_size = 2
    elif kind == "sequence":
        config.parallel_config.sequence_parallel_size = 2
    elif kind == "cache":
        config.cache_backend = "tea_cache"
    else:
        config.enforce_eager = True
    with pytest.raises(NotImplementedError):
        DiffusersAdapterPipeline(od_config=config)


def test_subfolder_and_config_only_component_use_normal_metadata_loaders(local_pipeline, unified):
    import shutil

    from diffusers.image_processor import VaeImageProcessor

    VaeImageProcessor(vae_scale_factor=2).save_config(local_pipeline / "settings")
    path = local_pipeline / "model_index.json"
    index = json.loads(path.read_text())
    index["settings"] = ["diffusers.image_processor", "VaeImageProcessor"]
    path.write_text(json.dumps(index))
    original = list(local_pipeline.iterdir())
    bundle = local_pipeline / "bundle"
    bundle.mkdir()
    for file in original:
        shutil.move(str(file), bundle / file.name)
    loader = loader_for(
        config_for(local_pipeline, diffusers_load_kwargs={"subfolder": "bundle", "local_files_only": True})
    )
    try:
        model, catalog = loader.build_structure()
        assert isinstance(model._pipeline.settings, VaeImageProcessor)
        assert model._pipeline.settings.config.vae_scale_factor == 2
        assert loader.context is not None
        assert {
            source.subfolder for declaration in loader.context.declarations.values() for source in declaration.sources
        } == {"bundle/transformer", "bundle/vae", "bundle/text_encoder"}
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, ())
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert storage.sealed
    finally:
        loader.close()


@pytest.mark.parametrize("entry", [[None, "AutoencoderKL"], ["diffusers", 3], ["diffusers"]])
def test_invalid_component_metadata_fails_before_model_construction(local_pipeline, monkeypatch, unified, entry):
    path = local_pipeline / "model_index.json"
    index = json.loads(path.read_text())
    index["vae"] = entry
    path.write_text(json.dumps(index))
    calls = []
    monkeypatch.setattr(
        AutoencoderKL, "from_config", classmethod(lambda cls, *args, **kwargs: calls.append("construct"))
    )
    loader = loader_for(config_for(local_pipeline))
    with pytest.raises(ConstructionError, match="component"):
        loader.build_structure()
    assert calls == []
    loader.close()


def test_disabled_component_has_no_source_requirement(local_pipeline, unified):
    (local_pipeline / "vae" / "diffusion_pytorch_model.safetensors").unlink()
    loader = loader_for(config_for(local_pipeline, diffusers_load_kwargs={"vae": None}))
    try:
        model, catalog = loader.build_structure()
        assert model._pipeline.vae is None
        assert set(catalog.entries) == {"transformer", "text_encoder"}
        loader.preflight(catalog, None)
    finally:
        loader.close()


def test_declared_diffusers_components_share_checkpoint_views(local_pipeline, unified):
    components = {name: {"mode": "module"} for name in ("transformer", "vae", "text_encoder")}
    policy = parse_policy_choice(None, {"components": components}, host=HostPolicy(True, 0))
    offloader = CPUOffloader(loader_for(config_for(local_pipeline), policy))
    with closing(offloader.start()) as handle, torch.inference_mode():
        assert {unit.component for unit in offloader.units} == components.keys()
        for unit in offloader.units:
            ranges = offloader.storage.ranges(unit)
            assert ranges and all(r.mapping.kind == "checkpoint" and r.read_only for r in ranges)
        sample = torch.randn(1, 3, 4, 4)
        expected = AutoencoderKL.from_pretrained(local_pipeline / "vae")(sample).sample
        torch.testing.assert_close(handle.model._pipeline.vae(sample).sample, expected, rtol=0, atol=0)
