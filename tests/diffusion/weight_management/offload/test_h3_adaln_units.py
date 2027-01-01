# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import math
from dataclasses import replace
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native_fixtures
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload import test_fixed_transaction as fixed_fixtures
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion import registry
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload.plan import Transport, Trigger, UnitKind
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import startup_policy

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
single_rank_tp = native_fixtures.single_rank_tp
native_checkpoint = native_fixtures.native_checkpoint

fixed_case = fixed_fixtures.fixed_case


def _config(backend, name, **fields):
    return OmniDiffusionConfig(
        weight_backend=backend,
        model_class_name=name,
        pin_cpu_memory=False,
        enforce_eager=True,
        **fields,
    )


def _native_pipeline_options(single_rank_tp, native_checkpoint, monkeypatch):
    from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

    from vllm_omni.diffusion.data import TransformerConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.platforms import current_omni_platform

    root = native_checkpoint
    (root / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "fl2va"}}))
    text = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=52,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    vision = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        num_position_embeddings=16,
        out_hidden_size=32,
    )
    Qwen3VLConfig(text_config=text.to_dict(), vision_config=vision.to_dict()).save_pretrained(root / "text_encoder")
    monkeypatch.setattr(
        type(current_omni_platform),
        "get_diffusion_attn_backend_cls",
        classmethod(lambda cls, *a, **k: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"),
    )
    monkeypatch.setattr(h3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(h3, "_dit_rank_world", lambda: (None, 0, 1))
    monkeypatch.setattr(h3, "get_text_encoder_tp_group", lambda size: single_rank_tp)
    monkeypatch.setattr(h3.Qwen2TokenizerFast, "from_pretrained", lambda *a, **k: object())
    monkeypatch.setattr(
        h3.Qwen3VLProcessor,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(image_processor=SimpleNamespace(merge_size=1)),
    )
    options = _config(
        "unified",
        "MiniMaxH3Pipeline",
        model=str(root.parent),
        task_type="fl2va",
        trust_remote_code=True,
        dtype=torch.bfloat16,
        tf_model_config=TransformerConfig.from_dict(
            dict(
                num_layers=4,
                token_refiner_num_layers=2,
                hidden_size=32,
                num_attention_heads=4,
                attention_head_dim=8,
                ffn_hidden_size=64,
                latents_dim=4,
                audio_latents_dim=4,
                patch_size=(1, 2, 2),
                text_dim=32,
                timestep_input_dim=16,
                time_embed_hidden_size=32,
                time_embed_dim=16,
                adaln_out_features=18 * 32,
                final_adaln_out_features=2 * 32,
                rope_inv_freq_len=1,
            )
        ),
    )
    return options


@pytest.fixture
def native_pipeline(unified, single_rank_tp, native_checkpoint, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.diffusion.weight_management.loader.context import StructureContext

    options = _native_pipeline_options(single_rank_tp, native_checkpoint, monkeypatch)
    cls = registry.resolve_diffusion_pipeline_cls(options)
    assert cls is not None
    assert cls is h3.MiniMaxH3Pipeline
    with set_current_vllm_config(VllmConfig()), StructureContext() as context:
        pipeline = cls(od_config=options)
        assert type(pipeline.transformer) is h3.MiniMaxH3DiTModel
        assert type(pipeline.text_encoder) is h3.MiniMaxH3Qwen3VLEncoder
        assert pipeline.video_vae is not None and pipeline.audio_vae is not None
        assert all(parameter.is_meta for parameter in pipeline.parameters())
        context.check_violations()
        yield pipeline
        context.check_violations()


def test_declared_adaln_group_matches_all_actual_native_projection_linears(native_pipeline):
    model = native_pipeline
    options = _config(
        "unified",
        type(model).__name__,
        diffusion_offload_policy={"components": {"dit": {"mode": "layer", "units": "adaln"}}},
    )
    policy = startup_policy(options, log=False)
    catalog = build_catalog(model)
    plan = UnifiedOffloader(replace(make_startup_context(), od_config=options)).plan(catalog, topology(), policy)
    expected = tuple(
        ("transformer." + name + ".linear", module.linear)
        for name, module in model.transformer.named_modules()
        if isinstance(module, MiniMaxH3AdalnProj)
    )
    units = tuple(plan.units.values())
    actual = tuple((path, attrgetter(path)(model)) for unit in units for path in unit.roots)
    assert tuple((name, id(module)) for name, module in actual) == tuple(
        (name, id(module)) for name, module in expected
    )
    assert len({id(module) for _, module in actual}) == len(actual)
    assert not any(left != right and right.startswith(left + ".") for left, _ in actual for right, _ in actual)
    assert any(name == "transformer.final_layer.adaln_proj.linear" for name, _ in actual)
    assert all(
        unit.kind is UnitKind.GROUP and unit.trigger is Trigger.RING and unit.transport is Transport.RANK_LOCAL
        for unit in units
    )
    wanted = {id(tensor) for _, module in expected for tensor in (*module.parameters(), *module.buffers())}
    grouped = {id(attrgetter(name)(model)) for unit in units for name in unit.tensors}
    assert grouped == wanted
    for tensor in catalog.entries["transformer"].tensors:
        if tensor.name.startswith("transformer.token_refiner."):
            assert plan.placement(tensor.name).residency == "device" and plan.placement(tensor.name).unit_id is None


class ProjectionPipeline(torch.nn.Module):
    def __init__(self, root, options):
        super().__init__()
        from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
        from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
        from vllm_omni.diffusion.models.minimax_h3.unified_build import declare_native_components

        self.transformer = MiniMaxH3DiTModel(options)
        declare_native_components(self)
        declare_weights(self.transformer, sources=WeightSource(str(root), files=("model.safetensors",)))


@pytest.mark.parametrize("dynamic,fused", [(False, False), (True, False), (False, True), (True, True)])
def test_actual_native_group_forwards_cache_eviction_refill_and_mutated_atomic_roots(
    unified, single_rank_tp, fixed_case, tmp_path, monkeypatch, mocker, dynamic, fused
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from safetensors.torch import save_file
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.lora.request import LoRARequest
    from vllm.model_executor.layers.linear import LinearBase

    from tests.diffusion.weight_management.loader.test_overlay import adapter
    from tests.diffusion.weight_management.offload.test_h3_cache_generation import NativeStorage
    from vllm_omni.diffusion.data import TransformerConfig
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.diffusion.weight_management.components import weight_generation
    from vllm_omni.diffusion.weight_management.loader.context import StructureContext
    from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
    from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module
    from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
    from vllm_omni.lora.manager import LoRAManager
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(
        type(current_omni_platform),
        "get_diffusion_attn_backend_cls",
        classmethod(lambda cls, *a, **k: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"),
    )
    options = _config(
        "unified",
        "MiniMaxH3Pipeline",
        model=str(tmp_path),
        dtype=torch.bfloat16,
        tf_model_config=TransformerConfig.from_dict(
            dict(
                num_layers=2,
                token_refiner_num_layers=1,
                hidden_size=8,
                num_attention_heads=1,
                attention_head_dim=8,
                ffn_hidden_size=16,
                latents_dim=4,
                audio_latents_dim=4,
                patch_size=(1, 2, 2),
                text_dim=8,
                timestep_input_dim=4,
                time_embed_hidden_size=8,
                time_embed_dim=4,
                adaln_out_features=18 * 8,
                final_adaln_out_features=2 * 8,
                rope_inv_freq_len=1,
            )
        ),
    )
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config), StructureContext() as context:
        skeleton = ProjectionPipeline(tmp_path, options)
        headers = [(name, tuple(value.shape), value.dtype) for name, value in skeleton.transformer.state_dict().items()]
        context.check_violations()
    weights = {
        name: (torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 32).to(dtype)
        for name, shape, dtype in headers
    }
    save_file(weights, tmp_path / "model.safetensors")
    target = "blocks.0.adaln_proj.linear"
    fusion_path, fuse_a, fuse_b = adapter(tmp_path, "fixed", 2, target=target, input_size=4, output_size=144)
    load_options = SimpleNamespace(
        **(
            vars(options)
            | dict(
                max_lora_rank=8 if dynamic else None,
                lora_path=fusion_path if fused else None,
                lora_backend="distill" if fused else "peft",
                lora_scale=1.0,
                enable_multithread_weight_load=False,
            )
        )
    )
    ctx = replace(make_startup_context(), od_config=load_options, vllm_config=vllm_config)
    loader = UnifiedLoader(ctx)
    monkeypatch.setattr(loader, "_construct", lambda: ProjectionPipeline(tmp_path, load_options))
    platform = fixed_case.platform
    platform.get_free_memory = lambda device: 10_000_000
    compute = platform.Stream()
    monkeypatch.setattr(platform.Stream, "wait_event", lambda self, event: None, raising=False)
    monkeypatch.setattr(platform.Event, "record", lambda self, stream=None: None, raising=False)
    platform.current_stream = lambda: compute
    platform.stream = lambda stream: nullcontext()
    platform.is_graph_capturing = lambda: False
    monkeypatch.setattr(runtime_module, "current_omni_platform", platform)
    monkeypatch.setattr(current_omni_platform, "current_stream", platform.current_stream, raising=False)
    runtime = manager = tx = storage = None
    try:
        model, catalog = loader.build_structure()
        assert isinstance(model.transformer, MiniMaxH3DiTModel)
        for module in model.modules():
            if isinstance(module, LinearBase):
                module._cpu_skip_gemm_dispatch = True
                module.quant_method.process_weights_after_loading(module)
        first = model.transformer.blocks[0].adaln_proj
        second = model.transformer.blocks[1].adaln_proj
        final = model.transformer.final_layer.adaln_proj
        linear = first.linear
        base = getattr(linear, "base_layer", linear)
        calls = mocker.spy(base.quant_method, "apply")
        original_parameter = base.weight
        policy = parse_policy_choice(
            None, {"components": {"dit": {"mode": "layer", "units": "adaln"}}}, host=HostPolicy(False, 0)
        )
        planner = UnifiedOffloader(ctx)
        plan = planner.plan(catalog, topology(), policy)
        assert len(plan.units) == 3
        assert tuple(unit.roots for unit in plan.units.values()) == tuple(
            (f"transformer.{name}.linear",)
            for name in ("blocks.0.adaln_proj", "blocks.1.adaln_proj", "final_layer.adaln_proj")
        )
        assert all(".base_layer" not in path for unit in plan.units.values() for path in unit.roots)
        plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
        plan.bind_groups({})
        preflight = loader.preflight(catalog, plan)
        reads = mocker.spy(preflight.reader_state, "_read")
        storage = NativeStorage(plan, model)
        tx = planner.prepare_materialization(model, plan, storage)
        storage.connect_writer()
        loader.write(model, storage, tx)
        manifest = loader.finalize(model, storage)
        runtime = tx.commit(manifest)
        written_reads = reads.call_count
        assert written_reads > 0
        loader.context.check_violations()
        loader.close()
        assert base.weight is original_parameter and base.weight.numel() == 0
        expected_weight = weights[target + ".weight"]
        if fused:
            expected_weight = (expected_weight.float() + fuse_b @ fuse_a).to(torch.bfloat16)
        embedding = torch.tensor([[0.25, 0.5, 0.75, 1.0]], dtype=torch.bfloat16)
        cache = model.transformer.adaln_cache

        def run(projection, value):
            cache.prepare(value)
            return torch.stack(projection(value), dim=1).reshape(value.shape[0], -1)

        def expected(value, weight=expected_weight, bias=weights[target + ".bias"]):
            return torch.nn.functional.linear(torch.nn.functional.silu(value), weight, bias)

        with runtime.execution(), runtime.grad_mode():
            torch.testing.assert_close(run(first, embedding), expected(embedding), rtol=0, atol=0)
            assert calls.call_count == 1
            torch.testing.assert_close(run(first, embedding), expected(embedding), rtol=0, atol=0)
            assert calls.call_count == 1
            run(second, embedding)
            assert base.weight.numel() == 0
            torch.testing.assert_close(run(first, embedding), expected(embedding), rtol=0, atol=0)
            assert calls.call_count == 1 and base.weight.numel() == 0
            changed = embedding + 0.125
            torch.testing.assert_close(run(first, changed), expected(changed), rtol=0, atol=0)
            assert calls.call_count == 2 and base.weight.numel() > 0
            expected_final = torch.nn.functional.linear(
                torch.nn.functional.silu(changed),
                weights["final_layer.adaln_proj.linear.weight"],
                weights["final_layer.adaln_proj.linear.bias"],
            )
            torch.testing.assert_close(run(final, changed), expected_final, rtol=0, atol=0)
            torch.testing.assert_close(run(final, changed), expected_final, rtol=0, atol=0)
        if dynamic:
            manager = LoRAManager(model, torch.device("cpu"), torch.bfloat16, catalog=catalog)
            path, a, b = adapter(tmp_path, "dynamic", 2, target=target, input_size=4, output_size=144)
            request = LoRARequest("dynamic", 7, path)
            manager.add_adapter(request)
            manager.set_active_adapter(request)
            assert weight_generation(model) == 1
            padded_a = torch.zeros(8, 4, dtype=torch.bfloat16)
            padded_b = torch.zeros(144, 8, dtype=torch.bfloat16)
            padded_a[:2].copy_(a)
            padded_b[:, :2].copy_(b)
            adapted = torch.addmm(expected(changed), torch.nn.functional.silu(changed) @ padded_a.T, padded_b.T)
            with runtime.execution(), runtime.grad_mode():
                torch.testing.assert_close(run(first, changed), adapted, rtol=0, atol=0)
                assert calls.call_count == 3
                torch.testing.assert_close(run(first, changed), adapted, rtol=0, atol=0)
                assert calls.call_count == 3
        assert reads.call_count == written_reads
        assert all(projection._weight_stager is None for projection in (first, second, final))
    finally:
        loader.close()
        if manager is not None:
            manager.close()
        if runtime is not None:
            runtime.close()
        elif tx is not None:
            tx.abort()
        elif storage is not None:
            storage.close()
