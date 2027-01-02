# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HF construction reads JSON, requires checked-in rules, and preserves legacy calls."""

from importlib.metadata import version

import pytest
import torch
from diffusers import AutoencoderKL
from transformers import AutoModel, BertConfig, BertModel

from vllm_omni.diffusion.model_loader import construct
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.loader.context import StructureContext, current_context
from vllm_omni.diffusion.weight_management.loader.rules import RuleTable

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def rule_fixture(cls="transformers.BertModel", post_construct=()):
    library = cls.partition(".")[0]
    return RuleTable(
        cls=cls,
        version=1,
        validated_with={library: version(library)},
        post_construct=post_construct,
    )


def post_construct(model):
    context = current_context()
    assert context is not None and context.phase == "CONSTRUCT"
    model.eval()


def test_prefetch_dispatch_resolves_root_shards_after_json_only_construction(tmp_path, monkeypatch, unified):
    import json
    from dataclasses import replace

    from safetensors.torch import save_file

    from tests.diffusion.weight_management.loader.test_reader import context_for
    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

    shards = {"weight": "model-00001-of-00002.safetensors", "bias": "model-00002-of-00002.safetensors"}
    for key, name in shards.items():
        save_file({key: torch.ones(2)}, tmp_path / name)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    rule: RuleTable = rule_fixture()
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    with StructureContext() as context:
        model = from_pretrained_with_prefetch(
            AutoModel.from_pretrained,
            str(tmp_path),
            subfolder="",
            prefetch_list=[],
            local_files_only=True,
            torch_dtype=torch.float64,
        )
        assert isinstance(model, BertModel)
        assert all(parameter.is_meta and parameter.dtype == torch.float64 for parameter in model.parameters())
        declaration = context.declarations[id(model)]
        assert declaration.sources == (
            construct.WeightSource(
                str(tmp_path),
                files=("model.safetensors",),
                index_file="model.safetensors.index.json",
                subfolder="",
                local_files_only=True,
            ),
        )
        assert declaration.rules is rule
        assert not context.trap.violations
        context.seal()
        reader = NativeReader(context_for(tmp_path), context.trap)
        (source,) = declaration.sources
        for root in (source, replace(source, subfolder=None)):
            stream = reader.resolve("encoder", root)
            assert [file.path for file in stream.files] == [str(tmp_path / name) for name in shards.values()]


@pytest.mark.parametrize("cached", [False, True])
def test_offline_hf_source_uses_only_selected_cached_snapshot(tmp_path, monkeypatch, unified, cached):
    from safetensors.torch import save_file

    from tests.diffusion.weight_management.loader.test_reader import context_for
    from tests.helpers.mock import patch_hf_snapshot_download
    from vllm_omni.diffusion.weight_management.errors import PreflightError
    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

    calls = []
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    (snapshot / "encoder").mkdir(parents=True)
    save_file({"weight": torch.ones(2)}, snapshot / "encoder" / "model.safetensors")

    def lookup(**kwargs):
        calls.append(kwargs)
        assert kwargs["local_files_only"] is True
        if not cached:
            raise FileNotFoundError("not cached")
        return str(snapshot)

    patch_hf_snapshot_download(monkeypatch, lookup, hf_home=tmp_path)
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule_fixture())
    monkeypatch.setattr(
        "vllm_omni.diffusion.model_loader.hub_prefetch.prefetch_subfolders",
        lambda *args, **kwargs: pytest.fail("offline source attempted prefetch"),
    )
    with StructureContext() as context:
        model = construct.hf_component(
            BertModel.from_pretrained,
            "org/test",
            subfolder="encoder",
            revision="pinned",
            local_files_only=True,
            cache_dir=tmp_path,
            config=BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1),
        )
        (source,) = context.declarations[id(model)].sources
        context.seal()
        reader = NativeReader(context_for(tmp_path), context.trap)
        if cached:
            stream = reader.resolve("encoder", source)
            assert stream.files[0].revision == "a" * 40
            assert str(tmp_path) not in str(stream.content_metadata())
        else:
            with pytest.raises(PreflightError, match="not cached"):
                reader.resolve("encoder", source)
    assert calls == [dict(repo_id="org/test", revision="pinned", local_files_only=True, cache_dir=str(tmp_path))]


def test_missing_rule_is_explicit_and_config_only_calls_still_work(tmp_path, unified):
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    assert isinstance(construct.hf_component(BertConfig.from_pretrained, str(tmp_path)), BertConfig)
    with StructureContext():
        with pytest.raises(ConstructionError, match="missing checked-in rule table.*BertModel") as error:
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), local_files_only=True)
        assert ".rules.generate" in str(error.value)


def test_diffusers_construction_uses_requested_dtype_and_restores_default(monkeypatch, unified):
    rule: RuleTable = rule_fixture(cls="diffusers.AutoencoderKL")
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    original_dtype = torch.get_default_dtype()
    with StructureContext() as context:
        model = construct.hf_component(
            AutoencoderKL.from_pretrained,
            "unused",
            config={"block_out_channels": (32,)},
            torch_dtype=torch.float16,
        )
        parameters = tuple(model.parameters())
        assert parameters and all(parameter.is_meta and parameter.dtype == torch.float16 for parameter in parameters)
        assert torch.get_default_dtype() == original_dtype
        assert context.declarations[id(model)].rules is rule
        assert not context.trap.violations
    assert torch.get_default_dtype() == original_dtype


def test_diffusers_constructor_error_restores_default_dtype(monkeypatch, unified):
    rule: RuleTable = rule_fixture(cls="diffusers.AutoencoderKL")
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule)
    original_dtype = torch.get_default_dtype()
    with StructureContext() as context:
        with pytest.raises(ValueError, match="must be divisible by num_groups"):
            construct.hf_component(
                AutoencoderKL.from_pretrained,
                "unused",
                config={"block_out_channels": (32,), "norm_num_groups": 3},
                torch_dtype=torch.float16,
            )
        assert torch.get_default_dtype() == original_dtype
        assert not context.declarations
    assert torch.get_default_dtype() == original_dtype


def test_hf_configuration_factory_must_return_its_resolved_model_class(tmp_path, monkeypatch, unified):
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(tmp_path)
    monkeypatch.setattr(construct, "_rule_for", lambda cls: rule_fixture())
    monkeypatch.setattr(BertModel, "_from_config", classmethod(lambda cls, config, **kwargs: torch.nn.Linear(1, 1)))
    with StructureContext() as context:
        with pytest.raises(ConstructionError, match="factory must return an instance of.*BertModel"):
            construct.hf_component(AutoModel.from_pretrained, str(tmp_path), local_files_only=True)
        assert not context.declarations


@pytest.mark.parametrize(
    "options",
    [
        {"device_map": "cpu"},
        {"low_cpu_mem_usage": False},
        {"quantization_config": None},
        {"offload_folder": "offload"},
        {"use_safetensors": True},
        {"force_download": True},
        {"token": "private"},
        {"token": False},
    ],
)
def test_loading_mechanisms_rejected_before_construction(tmp_path, unified, options):
    with StructureContext():
        with pytest.raises(ConstructionError, match="unsupported HF loading"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), **options)


def test_embedded_quantization_is_rejected_from_json(tmp_path, unified):
    config = BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1)
    config.quantization_config = {"quant_method": "gptq"}
    config.save_pretrained(tmp_path)
    with StructureContext():
        with pytest.raises(ConstructionError, match="embedded quantization_config"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), local_files_only=True)


def test_index_shard_names_are_literal_but_declared_globs_still_match(tmp_path):
    from safetensors.torch import save_file

    from tests.diffusion.weight_management.loader.test_reader import native_reader
    from vllm_omni.diffusion.weight_management.errors import PreflightError

    neighbor = tmp_path / "model.fp16_alt.safetensors"
    save_file({"weight": torch.ones(2)}, neighbor)
    (tmp_path / "model.safetensors.index.fp16.json").write_text('{"weight_map":{"weight":"model.fp16*.safetensors"}}')
    with native_reader(tmp_path) as reader:
        with pytest.raises(PreflightError, match="literal shard"):
            reader.resolve(
                "encoder", construct.WeightSource(str(tmp_path), index_file="model.safetensors.index.fp16.json")
            )
        stream = reader.resolve("encoder", construct.WeightSource(str(tmp_path), files=("model.fp16*.safetensors",)))
        assert [file.relative for file in stream.files] == [neighbor.name]


def test_hf_legacy_factory_receives_exact_args_and_no_retry():
    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return "unchanged"

    assert construct.hf_component(factory, "model", "positional", custom=True) == "unchanged"
    assert calls == [(("model", "positional"), {"custom": True})]


@pytest.mark.parametrize("variant, suffix", [(None, ""), ("fp16", ".fp16")])
def test_hf_source_metadata_and_callback_stay_in_construction(tmp_path, monkeypatch, unified, variant, suffix):
    import json

    from safetensors.torch import save_file

    from tests.diffusion.weight_management.loader.test_reader import context_for
    from vllm_omni.diffusion.weight_management.errors import PreflightError
    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

    folder = tmp_path / "encoder"
    BertConfig(hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1).save_pretrained(folder)
    weights = {"weight": torch.ones(2)}
    save_file(weights, folder / "model.fp16_alt.safetensors")
    table: RuleTable = rule_fixture(post_construct=(f"{__name__}.post_construct",))
    monkeypatch.setattr(construct, "_rule_for", lambda cls: table)
    with StructureContext() as context:
        model = construct.hf_component(
            BertModel.from_pretrained,
            str(tmp_path),
            subfolder="encoder",
            revision="r1",
            variant=variant,
            torch_dtype=torch.float64,
            low_cpu_mem_usage=True,
            local_files_only=True,
            add_pooling_layer=False,
        )
        assert model.pooler is None and not model.training
        (source,) = context.declarations[id(model)].sources
        assert source.revision == "r1" and source.local_files_only
        with pytest.raises(ConstructionError, match="bound classmethod"):
            construct.hf_component(lambda value: value, "anything")
        context.seal()
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError, match="Cannot find any model weights"):
            reader.resolve("encoder", source)
        exact = folder / f"model{suffix}.safetensors"
        save_file(weights, exact)
        assert [f.path for f in reader.resolve("encoder", source).files] == [str(exact)]
        shard = folder / f"model{suffix}-00001-of-00001.safetensors"
        save_file(weights, shard)
        (folder / f"model.safetensors.index{suffix}.json").write_text(
            json.dumps({"weight_map": {"weight": shard.name}})
        )
        assert [f.path for f in reader.resolve("encoder", source).files] == [str(shard)]


@pytest.mark.parametrize("key", ["state_dict", "gguf_file", "filename", "key_mapping", "offload_state_dict"])
def test_file_selectors_and_loading_controls_never_reach_model_constructor(tmp_path, unified, key):
    with StructureContext():
        with pytest.raises(ConstructionError, match="unsupported HF loading"):
            construct.hf_component(BertModel.from_pretrained, str(tmp_path), **{key: "forbidden"})
