# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real native H3 decoder checkpoints traverse the complete resident startup."""

import json
from contextlib import nullcontext
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.load import LoadConfig

from tests.diffusion.models.minimax_h3 import test_minimax_h3_unified as native_fixtures
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
from vllm_omni.diffusion.weight_management.errors import LifecycleError, RuntimeFault, WriteError
from vllm_omni.diffusion.weight_management.host.local_storage import PrivateHostStorage
from vllm_omni.diffusion.weight_management.host.manager import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.record import read_local_record
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import LoadState, StartupContext, WeightBackend
from vllm_omni.diffusion.weight_management.loader.context import current_context
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.runtime import UnifiedOffloadRuntime
from vllm_omni.diffusion.weight_management.startup import (
    clear_process_weight_backend,
    run_unified_startup,
    set_process_weight_backend,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native_checkpoint = native_fixtures.native_checkpoint
_ABSENT = object()


class CpuMemoryPools:
    """Use the worker's ordinary non-sleep pool behavior on CPU."""

    def weights(self):
        return nullcontext()

    def slots(self):
        return nullcontext()


def startup_context(root, dtype):
    config = OmniDiffusionConfig(
        model=str(root.parent),
        model_class_name="MiniMaxH3DecoderPipeline",
        dtype=dtype,
        task_type="fl2va",
        trust_remote_code=True,
        enforce_eager=True,
        cache_config={"minimax_h3_adaln_cache": False},
        weight_backend="unified",
    )
    return StartupContext(
        od_config=config,
        vllm_config=VllmConfig(),
        device=torch.device("cpu"),
        rank=0,
        local_rank=0,
        world_size=1,
        load_format="default",
        custom_pipeline_name=None,
        memory_pools=CpuMemoryPools(),
        policy=None,
        compile_enabled=False,
    )


@pytest.fixture(autouse=True)
def local_parallel_groups(monkeypatch):
    from vllm.utils.network_utils import get_file_store_init_method

    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    def cpu_available(cls, device=None):
        assert device is None or device.type == "cpu"
        return read_local_record(0, SysApi()).available_bytes

    monkeypatch.setattr(type(current_omni_platform), "get_free_memory", classmethod(cpu_available))
    init_method = get_file_store_init_method()
    torch.distributed.init_process_group("gloo", init_method=init_method, world_size=1, rank=0)
    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=init_method,
            backend="gloo",
        )
        initialize_model_parallel(backend="gloo")
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.fixture
def observed_startup(monkeypatch):
    observed = SimpleNamespace(loader=None, model=None, storage=None, final=None)
    build = UnifiedLoader.build_structure
    allocate = HostWeightManagerImpl.allocate
    seal = PrivateHostStorage.seal

    def observe_build(loader):
        model, catalog = build(loader)
        observed.loader = loader
        observed.model = model
        observed.parameter_ids = {name: id(tensor) for name, tensor in model.named_parameters(remove_duplicate=False)}
        observed.apply = [(module, module.__dict__.get("_apply", _ABSENT)) for module in model.modules()]
        observed.derived = {
            f"{path}.{name}": tensor.clone()
            for path, module in model.named_modules()
            for name, tensor in module._buffers.items()
            if tensor is not None and name in module._non_persistent_buffers_set
        }
        assert observed.parameter_ids and all(tensor.is_meta for tensor in model.parameters())
        return model, catalog

    def observe_allocate(manager, layout, share_plan, elections):
        storage = allocate(manager, layout, share_plan, elections)
        observed.manager = manager
        observed.storage = storage
        return storage

    def observe_seal(storage, final):
        seal(storage, final)
        observed.final = final

    monkeypatch.setattr(UnifiedLoader, "build_structure", observe_build)
    monkeypatch.setattr(HostWeightManagerImpl, "allocate", observe_allocate)
    monkeypatch.setattr(PrivateHostStorage, "seal", observe_seal)
    return observed


@pytest.fixture
def unified_owner():
    owner = object()
    try:
        yield owner
    finally:
        clear_process_weight_backend(owner=owner)


def assert_reader_closed(observed, original_load):
    assert observed.loader.context.phase == "CLOSED" and current_context() is None
    assert torch.load is original_load
    with pytest.raises(LifecycleError, match="closed"):
        next(observed.loader._preflight.reader_state.iter_tensors())


@pytest.mark.parametrize("stage_dtype", [torch.float32, torch.bfloat16])
def test_real_h3_decoder_full_startup_matches_legacy(native_checkpoint, observed_startup, unified_owner, stage_dtype):
    context = startup_context(native_checkpoint, stage_dtype)
    original_load = torch.load
    legacy_config = OmniDiffusionConfig(
        model=context.od_config.model,
        model_class_name="MiniMaxH3DecoderPipeline",
        dtype=stage_dtype,
        task_type="fl2va",
        trust_remote_code=True,
        enforce_eager=True,
    )
    with set_current_vllm_config(context.vllm_config):
        legacy = DiffusersPipelineLoader(LoadConfig(), legacy_config).load_model("cpu", device=context.device)
    audio_latent = torch.linspace(-0.1, 0.1, 64).reshape(2, 32, 1)
    reference_audio = legacy.audio_vae.decode_latent(audio_latent)
    set_process_weight_backend(WeightBackend.UNIFIED, owner=unified_owner)
    handle = run_unified_startup(context)
    model, runtime, catalog = handle.model, handle.runtime, handle.catalog
    try:
        assert type(model) is MiniMaxH3DecoderPipeline
        assert type(observed_startup.loader) is UnifiedLoader
        assert type(observed_startup.manager) is HostWeightManagerImpl
        assert type(observed_startup.storage) is PrivateHostStorage
        assert type(runtime) is UnifiedOffloadRuntime
        assert handle.state is LoadState.COMMITTED
        assert set(catalog.entries) == {"video_vae_decoder", "audio_vae"}
        assert all(entry.fully_resident for entry in catalog.entries.values())
        assert observed_startup.manager._layout.local_files == ()
        assert observed_startup.storage._phase == "sealed" and not observed_startup.storage._maps
        assert model.vae is model.video_vae
        assert model.video_vae.remote.model is model.video_vae.model
        assert model.audio_vae.remote.model is model.audio_vae.model
        assert not hasattr(model.video_vae.model, "encoder")
        assert not hasattr(model.video_vae.model, "quant_conv")
        assert not hasattr(model.audio_vae.model, "encoder")
        assert observed_startup.parameter_ids == {
            name: id(tensor) for name, tensor in model.named_parameters(remove_duplicate=False)
        }
        actual, expected = model.state_dict(), legacy.state_dict()
        assert actual.keys() == expected.keys()
        for name, tensor in actual.items():
            assert tensor.dtype == expected[name].dtype
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
        buffers = dict(model.named_buffers(remove_duplicate=False))
        reference_buffers = dict(legacy.named_buffers(remove_duplicate=False))
        assert buffers.keys() == reference_buffers.keys()
        assert observed_startup.derived
        for name, tensor in buffers.items():
            assert tensor.dtype == reference_buffers[name].dtype
            torch.testing.assert_close(tensor, reference_buffers[name], rtol=0, atol=0, msg=name)
        for name, tensor in observed_startup.derived.items():
            torch.testing.assert_close(attrgetter(name)(model), tensor, rtol=0, atol=0, msg=name)
        final = observed_startup.final
        assert final.entries and final.expected_digest == observed_startup.loader._preflight.expected_manifest.digest()
        assert any(entry.aliases for entry in final.entries)
        for entry in final.entries:
            assert entry.residency == "device" and entry.storage_key is None and entry.written == "self"
            assert final.live(entry.name)[0] is attrgetter(entry.name)(model)
            for alias in entry.aliases:
                assert attrgetter(alias)(model) is final.live(entry.name)[0]
        assert_reader_closed(observed_startup, original_load)
        with runtime.execution(), runtime.grad_mode():
            torch.testing.assert_close(model.audio_vae.decode_latent(audio_latent), reference_audio, rtol=0, atol=0)
            with pytest.raises(RuntimeFault, match="already executing"):
                with runtime.execution():
                    pass
        with pytest.raises(RuntimeFault, match="dtype"):
            model.audio_vae.model.half()
        with pytest.raises(ValueError, match="request probe"):
            with runtime.execution():
                raise ValueError("request probe")
        runtime.before_sleep()
        with pytest.raises(RuntimeFault, match="asleep"):
            with runtime.execution():
                pass
        runtime.after_wake()
        with runtime.execution(), runtime.grad_mode():
            torch.testing.assert_close(model.audio_vae.decode_latent(audio_latent), reference_audio, rtol=0, atol=0)
    finally:
        handle.close()
        handle.close()
    assert handle.state is LoadState.CLOSED
    for module, original in observed_startup.apply:
        assert module.__dict__.get("_apply", _ABSENT) is original
    with pytest.raises(LifecycleError, match="closed"):
        observed_startup.storage.connect_writer()


def test_real_h3_missing_decoder_weight_aborts_startup(native_checkpoint, observed_startup, unified_owner):
    path = native_checkpoint / "video_vae"
    config = json.loads((path / "config.json").read_text())
    checkpoint = path / "source" / config["source_safetensors_path"]
    tensors = load_file(checkpoint)
    missing = next(name for name in tensors if name.startswith("decoder."))
    del tensors[missing]
    save_file(tensors, checkpoint)
    context = startup_context(native_checkpoint, torch.bfloat16)
    original_load = torch.load
    set_process_weight_backend(WeightBackend.UNIFIED, owner=unified_owner)
    with pytest.raises(WriteError, match="missing native H3 VAE weights"):
        run_unified_startup(context)
    assert observed_startup.final is None
    assert all(parameter.is_meta for parameter in observed_startup.model.parameters())
    assert current_context() is None and torch.load is original_load
    assert observed_startup.loader.context.phase == "CLOSED"
    with pytest.raises(LifecycleError, match="closed"):
        observed_startup.storage.connect_writer()
