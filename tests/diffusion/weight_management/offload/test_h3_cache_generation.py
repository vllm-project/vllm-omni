# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import VllmConfig
from vllm.lora.request import LoRARequest

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native_fixtures
from tests.diffusion.models.minimax_h3.test_adaln_cache import _fixture, _ready
from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_overlay import adapter
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj, MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components, weight_generation
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module
from vllm_omni.diffusion.weight_management.offload import transaction
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
from vllm_omni.lora.manager import LoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
single_rank_tp = native_fixtures.single_rank_tp


class NativeStorage(Storage):
    def __init__(self, plan, model):
        super().__init__(plan, model)
        self.notes = set()

    def note_written(self, name):
        assert name not in self.notes
        self.notes.add(name)

    def seal(self, manifest):
        assert self.notes == self.views.keys()
        super().seal(manifest)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaln_cache = MiniMaxH3RuntimeAdalnCache()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].adaln_proj = MiniMaxH3AdalnProj(
            MiniMaxH3DiTArchConfig(hidden_size=2, time_embed_dim=2),
            36,
            None,
            expand_ratio=6,
            modality_num=3,
            prefix="blocks.0.adaln_proj",
            adaln_cache=self.adaln_cache,
        )

    def forward(self, embedding):
        self.adaln_cache.prepare(embedding)
        return torch.stack(self.blocks[0].adaln_proj(embedding), dim=1).reshape(embedding.shape[0], -1)


class TinyPipeline(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.transformer = TinyTransformer()
        self.encoder = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        declare_components(
            self,
            (
                ComponentDecl("dit", "dit", "transformer", repeated_blocks=("blocks",)),
                ComponentDecl("encoder", "text_encoder", "encoder"),
            ),
        )
        declare_weights(self.transformer, sources=WeightSource(str(root), files=("dit.safetensors",)))
        declare_weights(self.encoder, sources=WeightSource(str(root), files=("encoder.safetensors",)))

    def eval(self):
        super().eval()
        self.seed_output = self.transformer(self.conditioning)
        return self


@pytest.mark.parametrize("dynamic", [False, True], ids=["eval-seeded", "dynamic-postcommit-seeded"])
def test_native_h3_loaded_eval_seed_survives_automatic_offload_and_lora_generation(
    unified, single_rank_tp, tmp_path, monkeypatch, mocker, dynamic
):
    weight = torch.arange(72, dtype=torch.bfloat16).reshape(36, 2) / 32
    bias = torch.arange(36, dtype=torch.bfloat16) / 64
    save_file(
        {"blocks.0.adaln_proj.linear.weight": weight, "blocks.0.adaln_proj.linear.bias": bias},
        tmp_path / "dit.safetensors",
    )
    save_file({"weight": torch.eye(2, dtype=torch.bfloat16)}, tmp_path / "encoder.safetensors")
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        model_class_name="MiniMaxH3VideoPipeline",
        enable_prompt_embed_cache=False,
        quantization_config=None,
        max_lora_rank=8 if dynamic else None,
        lora_path=None,
        enable_multithread_weight_load=False,
    )
    ctx = replace(make_startup_context(), od_config=config, vllm_config=VllmConfig())
    loader = UnifiedLoader(ctx)
    monkeypatch.setattr(loader, "_construct", lambda: TinyPipeline(tmp_path))
    platform = SimpleNamespace(
        empty_cache=lambda: None,
        get_free_memory=lambda device: 1_000_000,
        is_graph_capturing=lambda: False,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    monkeypatch.setattr(runtime_module, "current_omni_platform", platform)
    runtime = manager = storage = tx = None
    try:
        model, catalog = loader.build_structure()
        model.conditioning = torch.tensor([[0.25, 0.5]], dtype=torch.bfloat16)
        linear = model.transformer.blocks[0].adaln_proj.linear
        base = getattr(linear, "base_layer", linear)
        base._cpu_skip_gemm_dispatch = True
        base.quant_method.process_weights_after_loading(base)
        computed = mocker.spy(base.quant_method, "apply")
        parameter = base.weight
        planner = UnifiedOffloader(ctx)
        policy = parse_policy_choice("module", None, host=HostPolicy(False, 0))
        plan = planner.plan(catalog, topology(), policy)
        assert set(plan.units) == {"dit/module", "encoder/module"}
        plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
        plan.bind_groups({})
        preflight = loader.preflight(catalog, plan)
        reads = mocker.spy(preflight.reader_state, "_read")
        storage = NativeStorage(plan, model)
        tx = planner.prepare_materialization(model, plan, storage)
        storage.connect_writer()
        loader.write(model, storage, tx)
        final = loader.finalize(model, storage)
        written_reads = reads.call_count
        assert written_reads > 0
        assert computed.call_count == 1 and not model.training and storage.sealed
        expected = torch.nn.functional.linear(torch.nn.functional.silu(model.conditioning), weight, bias)
        torch.testing.assert_close(model.seed_output, expected, rtol=0, atol=0)
        runtime = tx.commit(final)
        assert base.weight is parameter and parameter.numel() == 0
        assert weight_generation(model) == 0
        loader.context.check_violations()
        loader.close()
        cache = model.transformer.adaln_cache
        with runtime.execution(), runtime.grad_mode():
            actual = model.transformer(model.conditioning)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert computed.call_count == (2 if dynamic else 1)
            model.encoder(torch.ones(1, 2, dtype=torch.bfloat16))
            assert parameter.numel() == 0 and not runtime._transfer.resident("dit/module")
            actual = model.transformer(model.conditioning)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert computed.call_count == (2 if dynamic else 1)
            assert cache.hits >= (1 if dynamic else 2)
            assert reads.call_count == written_reads
        if dynamic:
            manager = LoRAManager(model, torch.device("cpu"), torch.bfloat16, catalog=catalog)
            path, a, b = adapter(
                tmp_path, "rank2", 2, target="blocks.0.adaln_proj.linear", input_size=2, output_size=36
            )
            request = LoRARequest("adaln", 1, path)
            manager.add_adapter(request)
            assert weight_generation(model) == 0
            manager.set_active_adapter(request)
            assert weight_generation(model) == 1
            expected_a = torch.zeros(8, 2, dtype=torch.bfloat16)
            expected_b = torch.zeros(36, 8, dtype=torch.bfloat16)
            expected_a[:2].copy_(a)
            expected_b[:, :2].copy_(b)
            torch.testing.assert_close(linear.lora_a_stacked[0][0, 0], expected_a, rtol=0, atol=0)
            torch.testing.assert_close(linear.lora_b_stacked[0][0, 0], expected_b, rtol=0, atol=0)
            activated = torch.nn.functional.silu(model.conditioning)
            changed = torch.addmm(expected, activated @ expected_a.T, expected_b.T)
            with runtime.execution(), runtime.grad_mode():
                actual = model.transformer(model.conditioning)
                torch.testing.assert_close(actual, changed, rtol=0, atol=0)
                assert computed.call_count == 3
                assert reads.call_count == written_reads
                model.encoder(torch.ones(1, 2, dtype=torch.bfloat16))
                actual = model.transformer(model.conditioning)
                torch.testing.assert_close(actual, changed, rtol=0, atol=0)
                assert computed.call_count == 3
                assert reads.call_count == written_reads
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


def test_unified_h3_sidecar_seed_and_project_share_generation_identity(unified, single_rank_tp, tmp_path):
    arch, weights, payload, _, path = _fixture(tmp_path)
    sidecar = _ready(arch, weights, path)
    cache = MiniMaxH3RuntimeAdalnCache()
    generation = [0]
    name = "final_layer.adaln_proj.linear"
    with torch.inference_mode():
        linear = nn.Linear(arch.time_embed_dim, 2 * arch.hidden_size, dtype=torch.bfloat16)
        linear.weight.copy_(weights[name + ".weight"])
        linear.bias.copy_(weights[name + ".bias"])
        original = linear.weight.clone()
        cache.seed(sidecar, {name: linear})
        cache.bind_weight_generation(lambda: generation[0])
        embedding = payload["time_embeddings"][1, :2].clone()
        cache.prepare(embedding)
        linear.weight.data = torch.empty(0, dtype=torch.bfloat16)
        calls = []

        def compute():
            calls.append(True)
            return linear(torch.nn.functional.silu(embedding).to(torch.bfloat16))

        actual = cache.project(name, linear, embedding, compute)
        torch.testing.assert_close(actual, payload["final_params"][1, :2], rtol=0, atol=0)
        assert calls == []
        linear.weight.data = original + 1
        generation[0] += 1
        actual = cache.project(name, linear, embedding, compute)
        assert calls == [True]
        torch.testing.assert_close(actual, compute(), rtol=0, atol=0)
