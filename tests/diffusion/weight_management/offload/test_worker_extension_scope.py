# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage, write_and_seal
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module
from vllm_omni.diffusion.weight_management.offload import transaction
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def vae_runtime(monkeypatch):
    model = nn.Module()
    model.vae = nn.Linear(3, 3, bias=False)
    model.dit = nn.Linear(3, 3, bias=False)
    declare_components(model, (ComponentDecl("vae", "vae", "vae"), ComponentDecl("dit", "dit", "dit")))
    catalog = build_catalog(model)
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    ctx.od_config.weight_backend = "unified"
    policy = parse_policy_choice(
        None, {"components": {"vae": {"mode": "module"}, "dit": {"mode": "module"}}}, host=HostPolicy(False, 0)
    )
    planner = UnifiedOffloader(ctx)
    plan = planner.plan(catalog, topology(), policy)
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    plan.bind_groups({})
    platform = SimpleNamespace(
        empty_cache=lambda: None, get_free_memory=lambda device: 100_000, is_graph_capturing=lambda: False
    )
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    monkeypatch.setattr(runtime_module, "current_omni_platform", platform)
    case = SimpleNamespace(
        model=model, catalog=catalog, ctx=ctx, plan=plan, storage=Storage(plan, model), platform=platform
    )
    tx = planner.prepare_materialization(model, plan, case.storage)
    manifest, case.values = write_and_seal(case, tx)
    case.runtime = tx.commit(manifest)
    yield case
    case.runtime.close()


def make_wrapper(case, extension):
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerWrapperBase

    class BaseWorker:
        def __init__(self, *, local_rank, rank, od_config, skip_load_model):
            self.od_config = od_config
            self.model_runner = case.runner
            self._weight_update_active = False
            self.weight_transfer_engine = None

        def ordinary(self):
            assert case.runtime._execution_thread is None
            return "ordinary"

        def load_model(self, **kwargs):
            case.calls.append(("load", kwargs))

        def _init_weight_transfer_engine(self):
            case.calls.append("transfer")

        def init_lora_manager(self):
            case.calls.append("lora")

    return WorkerWrapperBase(
        gpu_id=0, od_config=case.ctx.od_config, base_worker_class=BaseWorker, worker_extension_cls=extension
    )


@pytest.mark.parametrize("method", ["decode_video_latents_to_uint8", "decode_accumulated_video_latents_to_uint8"])
def test_real_dreamzero_decode_methods_load_selected_vae(vae_runtime, method):
    from vllm_omni.diffusion.models.dreamzero.video_export_worker import DreamZeroVideoExportWorkerExtension

    case = vae_runtime
    case.calls = []

    def decode(value):
        case.calls.append(value)
        return case.model.vae(torch.ones(1, 3)).reshape(1, 3, 1, 1, 1)

    pipeline = SimpleNamespace(decode_video_latents=decode, decode_accumulated_video_latents=decode)
    case.runner = SimpleNamespace(pipeline=pipeline, weight_runtime=SimpleNamespace(runtime=case.runtime))
    wrapper = make_wrapper(case, DreamZeroVideoExportWorkerExtension)
    assert case.model.vae.weight.numel() == 0
    argument = torch.ones(1) if method == "decode_video_latents_to_uint8" else "session"
    actual = wrapper.execute_method(method, argument)
    expected = torch.nn.functional.linear(torch.ones(1, 3), case.values["vae.weight"]).reshape(1, 3, 1, 1, 1)
    expected = DreamZeroVideoExportWorkerExtension._latents_to_uint8_frames(expected)
    assert torch.equal(actual, expected) and len(case.calls) == 1
    assert wrapper.execute_method("ordinary") == "ordinary"
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.dit(torch.ones(1, 3))
    assert case.model.vae.weight.numel() == 0


def test_extension_failure_releases_scope_and_original_error(vae_runtime):
    case = vae_runtime
    failure = ValueError("decode failed")
    case.calls = []
    case.runner = SimpleNamespace(weight_runtime=SimpleNamespace(runtime=case.runtime))

    class Extension:
        def decode(self):
            case.model.vae(torch.ones(1, 3))
            raise failure

    wrapper = make_wrapper(case, Extension)
    with pytest.raises(ValueError) as caught:
        wrapper.execute_method("decode")
    assert caught.value is failure and case.model.vae.weight.numel() == 0
    with case.runtime.execution(), case.runtime.grad_mode():
        case.model.vae(torch.ones(1, 3))


def test_actual_custom_reinitialization_closes_runtime_outside_scope(vae_runtime, monkeypatch):
    from vllm_omni.diffusion.worker import diffusion_worker as worker_module

    case = vae_runtime
    case.calls = []
    case.runner = SimpleNamespace(
        weight_runtime=SimpleNamespace(runtime=case.runtime), close_weight_runtime=case.runtime.close
    )
    monkeypatch.setattr(worker_module, "current_omni_platform", case.platform)
    wrapper = make_wrapper(case, worker_module.CustomPipelineWorkerExtension)
    wrapper.execute_method("re_init_pipeline", {"pipeline_class": "test.Pipeline"})
    assert case.calls == [
        ("load", {"load_format": "custom_pipeline", "custom_pipeline_name": "test.Pipeline"}),
        "transfer",
        "lora",
    ]
    assert case.storage.close_count == 1


@pytest.mark.parametrize("backend", ["legacy", "unified"])
def test_extension_without_runtime_preserves_direct_dispatch(vae_runtime, backend):
    case = vae_runtime
    case.ctx.od_config.weight_backend = backend
    case.calls = []
    case.runner = SimpleNamespace(weight_runtime=None)

    class Extension:
        def value(self, argument):
            return argument + 1

    wrapper = make_wrapper(case, Extension)
    assert wrapper.execute_method("value", 4) == 5
