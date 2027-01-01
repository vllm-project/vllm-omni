# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.loader.test_reader import context_for
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.adapters import prepare_adapters
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def native_model(header, tmp_path, dtype):
    model = nn.Module()
    model.transformer = nn.Module()
    head_dim = 4 if hasattr(header, "config") else 2
    model.transformer.arch = SimpleNamespace(attention_head_dim=head_dim, num_layers=1, token_refiner_num_layers=0)
    base: dict[str, torch.Tensor] = {}
    for entry in header.entries:
        parent = model.transformer
        bits = entry.checkpoint_name.split(".")
        for bit in bits[:-1]:
            if not hasattr(parent, bit):
                parent.add_module(bit, nn.Module())
            parent = getattr(parent, bit)
        if not hasattr(parent, bits[-1]):
            parent.register_parameter(bits[-1], nn.Parameter(torch.empty(entry.shape, dtype=dtype, device="meta")))
        if not entry.assignment:
            base.setdefault(entry.checkpoint_name, torch.ones(entry.shape, dtype=dtype))
    model.text_encoder = nn.Linear(2, 2, bias=False, device="meta")
    save_file(base, tmp_path / "base.safetensors")
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "encoder.safetensors")
    model.weights_sources = [
        SimpleNamespace(
            model_or_path=str(tmp_path / file),
            prefix=prefix,
            allow_patterns_overrides=None,
            subfolder=None,
            revision=None,
            weight_name_patterns=(),
        )
        for file, prefix in (("base.safetensors", "transformer."), ("encoder.safetensors", "text_encoder."))
    ]
    declare_components(
        model, (ComponentDecl("dit", "dit", "transformer"), ComponentDecl("encoder", "text_encoder", "text_encoder"))
    )
    return model, base


@pytest.mark.parametrize("format", ["fasth3", "vdn"])
@pytest.mark.parametrize(
    "checkpoint,stage",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.float16),
    ],
)
def test_native_fusion_matches_existing_legacy_arithmetic(tmp_path, monkeypatch, format, checkpoint, stage):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_vdnh3 import _write_artifact
    from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint
    from vllm_omni.diffusion.weight_management.loader.loader import _modules
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(type(current_omni_platform), "get_torch_device", classmethod(lambda cls: torch.device("cpu")))
    path = tmp_path / "adapter"
    if format == "fasth3":
        _write_adapter(
            path / "adapter_model.safetensors",
            tensors={
                "transformer_blocks.0.attn.norm_q.diff": torch.ones(6) / 30,
                "transformer_blocks.0.attn.to_out.0.diff_b": torch.ones(4) / 17,
            },
        )
        header = FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
        legacy = FastH3WeightFusion.from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
    else:
        _write_artifact(path)
        header = VDNCheckpoint.header_from_path(path, head_dim=4)
        legacy = VDNCheckpoint.from_path(path, head_dim=4)
    model, base = native_model(header, tmp_path, checkpoint)
    expected = {"transformer." + name: value.to(stage) for name, value in legacy.apply(base.items())}
    ctx = context_for(tmp_path)
    ctx = replace(
        ctx,
        od_config=SimpleNamespace(
            **{**vars(ctx.od_config), "dtype": stage}, lora_path=str(path), lora_backend="peft", lora_scale=1.0
        ),
    )
    with StructureContext() as context:
        catalog = build_catalog(model)
        prepared = prepare_adapters(ctx, model, catalog)
        assert [manifest.format for manifest in prepared.manifests] == [format]
        reader = NativeReader(ctx, context.trap, adapters=prepared)
        reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))
        names = []
        for name, value in reader.iter_tensors(pipeline=True):
            names.append(name)
            if name not in expected:
                continue
            target = torch.empty(value.shape, dtype=stage)
            target.copy_(value.to(dtype=stage))
            assert torch.equal(target, expected[name]), name
            if target.ndim == 2:
                selected = (
                    value.reshape(-1, 2, value.shape[-1])
                    .transpose(0, 1)
                    .reshape(value.shape)
                    .narrow(1, 1, value.shape[1] - 1)
                )
                out = torch.empty(selected.shape, dtype=stage)
                out.copy_(selected.to(dtype=stage))
                wanted = expected[name].reshape(-1, 2, value.shape[-1]).transpose(0, 1).reshape(value.shape)[:, 1:]
                assert torch.equal(out, wanted), name
        assert (
            sum(
                name.startswith("transformer.") and (index == 0 or not names[index - 1].startswith("transformer."))
                for index, name in enumerate(names)
            )
            == 1
        )
        context.check_violations()


def test_vdn_rounds_each_sorted_adapter_before_stage_conversion(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_vdnh3 import _write_artifact
    from vllm_omni.diffusion.models.minimax_h3.vdnh3 import VDNCheckpoint
    from vllm_omni.diffusion.weight_management.loader.loader import _modules
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(type(current_omni_platform), "get_torch_device", classmethod(lambda cls: torch.device("cpu")))
    path = tmp_path / "adapter"
    _write_artifact(path)
    for name in ("default", "turbo"):
        save_file(
            {
                f"transformer_blocks.0.attn.orig.to_k.lora_A.{name}.weight": torch.ones(1, 6),
                f"transformer_blocks.0.attn.orig.to_k.lora_B.{name}.weight": torch.full((8, 1), 0.0015),
            },
            path / "adapters" / name / "adapter_model.safetensors",
        )
    header = VDNCheckpoint.header_from_path(path, head_dim=4)
    for dtype in (torch.float32, torch.bfloat16):
        model, base = native_model(header, tmp_path, dtype)
        legacy = VDNCheckpoint.from_path(path, head_dim=4)
        expected = dict(legacy.apply(base.items()))["blocks.0.attn.qkv_proj.weight"]
        ctx = context_for(tmp_path)
        ctx.od_config.dtype = torch.bfloat16
        ctx.od_config.lora_path, ctx.od_config.lora_scale, ctx.od_config.lora_backend = str(path), 1.0, "peft"
        with StructureContext() as context:
            catalog = build_catalog(model)
            reader = NativeReader(ctx, context.trap, adapters=prepare_adapters(ctx, model, catalog))
            reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))
            value = next(
                tensor for name, tensor in reader.iter_tensors(pipeline=True) if name.endswith("qkv_proj.weight")
            )
            result = torch.empty(value.shape, dtype=torch.bfloat16)
            result.copy_(value.to(dtype=torch.bfloat16))
            assert torch.equal(result.view(torch.uint8), expected.to(torch.bfloat16).view(torch.uint8))
            assert result[4, 0].item() == (1.0078125 if dtype == torch.float32 else 1.0)


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("format", ["fasth3", "vdn"])
def test_native_pipeline_fusion_dispatch_owns_only_its_mode(unified, format):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._unified_weights = unified
    pipeline._regenerate = pipeline._fasth3_checkpoint = None
    events, values = [], {}

    def apply(weights):
        events.append("apply")
        return ((name, value + 1) for name, value in weights)

    adapter = SimpleNamespace(
        apply=apply,
        validate=lambda *args: events.append("validate"),
        validate_fully_applied=lambda *args: events.append("validate"),
    )
    pipeline._fasth3 = adapter if format == "fasth3" else None
    pipeline._vdn = adapter if format == "vdn" else None
    pipeline.transformer = nn.Module()

    def load(weights):
        values.update(weights)
        return set(values)

    pipeline.transformer.load_weights = load
    pipeline.transformer.post_load_weights = lambda: events.append("post")
    pipeline.transformer.vdn_parameter_names = lambda: set()
    pipeline._finish_adaln_sidecar = lambda component: events.append("finish")
    loaded = pipeline.load_weights((("transformer.weight", torch.ones(1) * (2 if unified else 1)),))
    assert loaded == {"transformer.weight"} and values["weight"].item() == 2.0
    assert events == (["post", "finish"] if unified else ["apply", "post", "finish", "validate"])


def test_assignment_shapes_use_the_actual_tp_shard_axis():
    from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

    from vllm_omni.diffusion.weight_management.loader.reader import _assignment_shape

    module = nn.Module()
    target = nn.Parameter(torch.empty(2, 3, device="meta"))
    target.weight_loader = sharded_weight_loader(0)
    assert _assignment_shape(module, target, "weight", 2) == (4, 3)
    target.weight_loader = sharded_weight_loader(1)
    assert _assignment_shape(module, target, "weight", 2) == (2, 6)
    plain = nn.Parameter(torch.empty(2, 3, device="meta"))
    assert _assignment_shape(module, plain, "weight", 2) == (2, 3)


def test_native_profile_admits_fusion_only_where_its_producer_exists(tmp_path):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_minimax_h3_unified import _config
    from vllm_omni.diffusion.models.minimax_h3.unified_build import validate_native_profile
    from vllm_omni.diffusion.weight_management.errors import ConstructionError
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        config = _config(lora_path=str(path))
        validate_native_profile(config)
        with pytest.raises(ConstructionError, match="generation pipeline"):
            validate_native_profile(config, decoder=True)
    finally:
        clear_process_weight_backend(owner=owner)


def test_fasth3_unified_serving_contract_skips_legacy_offload_query(tmp_path, monkeypatch):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from tests.diffusion.models.minimax_h3.test_minimax_h3_unified import _config
    from vllm_omni.diffusion.models.minimax_h3 import fasth3
    from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path)
    header = fasth3.FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=1, num_refiner_blocks=0)
    monkeypatch.setattr(fasth3, "offload_enabled", lambda config: pytest.fail("unified read legacy offload policy"))
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        header.check_serving_contract(partition="fl2va", od_config=_config(), video_shift=12, audio_shift=3)
    finally:
        clear_process_weight_backend(owner=owner)


def test_vsa_missing_gate_fails_before_writes(tmp_path):
    from tests.diffusion.models.minimax_h3.test_minimax_h3_fasth3 import _write_adapter
    from vllm_omni.diffusion.models.minimax_h3.fasth3 import FastH3WeightFusion

    path = tmp_path / "adapter_model.safetensors"
    _write_adapter(path, blocks=2, tensors={"transformer_blocks.0.attn.to_gate_compress.set_weight": torch.ones(1, 4)})
    header = FastH3WeightFusion.header_from_path(path, head_dim=2, num_blocks=2, num_refiner_blocks=0)
    model, _ = native_model(header, tmp_path, torch.float32)
    model.transformer.arch.num_layers = 2
    missing = nn.Module()
    missing.weight = nn.Parameter(torch.empty(1, 4, device="meta"))
    model.transformer.blocks.get_submodule("1").attn.to_gate_compress = missing
    ctx = context_for(tmp_path)
    ctx.od_config.lora_path, ctx.od_config.lora_backend, ctx.od_config.lora_scale = str(path), "peft", 1.0
    with pytest.raises(PreflightError, match="FastH3 gate mismatch.*missing"):
        prepare_adapters(ctx, model, build_catalog(model))


def test_vdn_extra_sources_expands_tilde_direct_checkpoint_dir(tmp_path, monkeypatch):
    from vllm_omni.diffusion.weight_management.loader.adapters.types import AdapterLocation
    from vllm_omni.diffusion.weight_management.loader.adapters.vdn import VDNFormat

    monkeypatch.setenv("HOME", str(tmp_path))
    ckpt = tmp_path / "direct_vdn"
    ckpt.mkdir()
    (ckpt / "model_spec.json").write_text("{}", encoding="utf-8")
    sources = VDNFormat().extra_sources(AdapterLocation("~/direct_vdn", None, None, "vdn"))
    assert len(sources) == 1
    assert sources[0].files == ("linear_branch/model.safetensors",)
