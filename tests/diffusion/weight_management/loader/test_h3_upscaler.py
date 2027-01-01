# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import VllmConfig

from tests.diffusion.weight_management.fakes import FakeHostStorage, make_startup_context
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import latent_upscaler as up
from vllm_omni.diffusion.models.minimax_h3 import unified_build
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.models.minimax_h3.unified_build import declare_native_components, validate_native_profile
from vllm_omni.diffusion.weight_management.errors import ConstructionError, PlanningError, PreflightError, WriteError
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
from vllm_omni.diffusion.weight_management.offload import create_offloader, transaction
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
_MEAN = [0.03 * index for index in range(24)]
_STD = [1.0 + 0.01 * index for index in range(24)]


class NativeUpscalePipeline(MiniMaxH3Pipeline):
    def __init__(self, config):
        nn.Module.__init__(self)
        self._unified_weights = True
        validate_native_profile(config)
        self.latent_upscaler = up.resolve_minimax_h3_latent_upscaler(
            config, device=torch.device("cpu"), latent_stats=lambda: (_MEAN, _STD)
        )
        self.upscaler_alias = self.latent_upscaler
        declare_native_components(self)


@pytest.fixture(autouse=True)
def assert_dense_copy_targets(monkeypatch):
    writer = unified_build.write_native_vae

    def copy(module, weights):
        tensors = dict(module.named_parameters())
        pointers = {name: tensor.data_ptr() for name, tensor in tensors.items()}
        written = writer(module, weights)
        assert tensors == dict(module.named_parameters())
        assert pointers == {name: tensor.data_ptr() for name, tensor in module.named_parameters()}
        return written

    monkeypatch.setattr(unified_build, "write_native_vae", copy)


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(19)
    arch = up.MiniMaxH3LatentUpscalerArch(channels=32, in_blocks=1, out_blocks=1, temporal_kernel=3)
    state = up.MiniMaxH3LatentResizer3D(arch).state_dict()
    path = tmp_path / "legacy.pth"
    torch.save(state, path)
    reference = up.load_minimax_h3_latent_upscaler(
        path, device=torch.device("cpu"), dtype=torch.float32, latents_mean=_MEAN, latents_std=_STD
    )
    return state, reference, tmp_path


def loader_for(path, monkeypatch, dtype=torch.float32):
    config = OmniDiffusionConfig(
        model=str(path.parent),
        model_class_name="MiniMaxH3Pipeline",
        dtype=torch.float32,
        task_type="fl2va",
        enforce_eager=True,
        cache_backend="none",
        cache_config={"minimax_h3_adaln_cache": False},
        additional_config={"latent_upscaler_path": str(path), "latent_upscaler_dtype": str(dtype).split(".")[-1]},
    )
    ctx = replace(make_startup_context(), od_config=config, vllm_config=VllmConfig())
    loader = UnifiedLoader(ctx)
    monkeypatch.setattr(loader, "_construct", lambda: NativeUpscalePipeline(config))
    return loader


def save_checkpoint(state, path, nested=False, prefixed=False, format=None):
    selected = {("upscaler." if prefixed else "") + name: value for name, value in state.items()}
    if prefixed:
        selected["discarded_training_tensor"] = torch.ones(1)
    if format == "safetensors" or format is None and path.suffix == ".safetensors":
        save_file(selected, path)
    else:
        torch.save({"model": selected, "epoch": 3} if nested else selected, path)


@pytest.mark.parametrize(
    "suffix,nested,prefixed,format",
    [
        (".safetensors", False, False, "safetensors"),
        (".safetensors", False, True, "safetensors"),
        (".pth", False, False, "torch"),
        (".pth", True, True, "torch"),
        (".bin", True, False, "torch"),
        (".bin", False, True, "torch"),
        (".safetensors", True, True, "torch"),
        (".bin", False, True, "safetensors"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_upscale_full_loader_matches_legacy(
    checkpoint, monkeypatch, unified, suffix, nested, prefixed, format, dtype
):
    state, reference, root = checkpoint
    reference.resizer.to(dtype=dtype)
    reference.dtype = dtype
    path = root / ("weights" + suffix)
    save_checkpoint(state, path, nested, prefixed, format)
    eager_read = Mock(side_effect=AssertionError("eager upscaler payload read"))
    monkeypatch.setattr(up, "_read_state_dict", eager_read)
    reads = []
    read = NativeReader._read

    def record_read(reader, *args):
        reads.append(args[1].name)
        return read(reader, *args)

    monkeypatch.setattr(NativeReader, "_read", record_read)
    monkeypatch.setattr(
        transaction,
        "current_omni_platform",
        SimpleNamespace(
            empty_cache=lambda: None,
            get_free_memory=lambda device: 1 << 40,
        ),
    )
    loader = loader_for(path, monkeypatch, dtype)
    runtime = None
    try:
        model, catalog = loader.build_structure()
        assert not reads and not eager_read.called
        entry = catalog.entries["latent_upscaler"]
        assert entry.decl.role == "other" and entry.roots == ("latent_upscaler.resizer",)
        assert len(catalog.entries) == 1
        assert model.upscaler_alias is model.latent_upscaler
        resizer = model.latent_upscaler.resizer
        original = dict(resizer.named_parameters())
        assert all(t.is_meta and t.dtype == dtype for t in original.values())
        declaration = loader.context.declarations[id(resizer)]
        source = declaration.sources[0]
        assert source.format == format
        assert source.nested_key == ("model" if nested else None)
        assert source.strip_prefix == ("upscaler." if prefixed else "")
        assert source.include == (("upscaler.*",) if prefixed else ())
        assert model.latent_upscaler._unified_weights
        offloader = create_offloader(loader.ctx)
        plan = offloader.plan(catalog, topology(), None)
        assert not plan.units and plan.components["latent_upscaler"].fully_resident
        selected = parse_policy_choice(
            None, {"components": {"latent_upscaler": {"mode": "module"}}}, host=HostPolicy(False, 0)
        )
        with pytest.raises(PlanningError, match="role 'other'"):
            offloader.plan(catalog, topology(), selected)
        loader.preflight(catalog, plan)
        assert not reads
        plan.bind_groups({})
        storage = FakeHostStorage()
        tx = offloader.prepare_materialization(model, plan, storage)
        loader.write(model, storage, tx)
        pointers = {name: tensor.data_ptr() for name, tensor in resizer.named_parameters()}
        final = loader.finalize(model, storage)
        loader.close()
        runtime = tx.commit(final)
        assert reads and len(reads) == len(state)
        assert original == dict(resizer.named_parameters())
        assert pointers == {name: tensor.data_ptr() for name, tensor in resizer.named_parameters()}
        assert all(item.residency == "device" and item.written == "self" for item in final.entries)
        assert any(item.aliases for item in final.entries)
        for name, tensor in resizer.state_dict().items():
            torch.testing.assert_close(tensor, reference.resizer.state_dict()[name], rtol=0, atol=0)
        model.latent_upscaler.resizer.to = Mock(side_effect=AssertionError("manual upscaler movement"))
        latent = torch.linspace(-0.2, 0.2, 24 * 2 * 2 * 2).reshape(1, 24, 2, 2, 2)
        target = up.MiniMaxH3LatentUpscaleTarget(3, 4, 1.75)
        expected = reference.upscale(latent, target)
        with runtime.execution(), runtime.grad_mode():
            torch.testing.assert_close(model._upscaled_latent(latent, target), expected, rtol=0, atol=0)
    finally:
        loader.close()
        if runtime is not None:
            runtime.close()


@pytest.mark.parametrize("host", [False, True])
def test_dense_writer_preserves_bound_targets(checkpoint, monkeypatch, unified, host):
    state, _, root = checkpoint
    path = root / "weights.safetensors"
    save_checkpoint(state, path)
    loader = loader_for(path, monkeypatch, torch.bfloat16)
    try:
        model, catalog = loader.build_structure()
        original = dict(model.named_parameters(remove_duplicate=False))
        preflight = loader.preflight(catalog, None)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names if host else ())
        loader.write(model, storage, Transaction(storage))
        final = loader.finalize(model, storage)
        assert original == dict(model.named_parameters(remove_duplicate=False))
        for name, tensor in model.latent_upscaler.resizer.state_dict().items():
            torch.testing.assert_close(tensor, state[name].to(torch.bfloat16), rtol=0, atol=0)
        for entry in final.entries:
            tensor = final.live(entry.name)[0]
            for alias in entry.aliases:
                assert original[alias] is tensor
            if host:
                assert entry.residency == "host" and tensor.data_ptr() == storage.views[entry.name].data_ptr()
    finally:
        loader.close()


@pytest.mark.parametrize("kind", ["empty", "rank", "attention"])
def test_invalid_architecture_fails_before_resizer_allocation(checkpoint, monkeypatch, unified, kind):
    state, _, root = checkpoint
    if kind == "empty":
        state = {}
    elif kind == "rank":
        state = {**state, "conv_in.weight": torch.zeros(1, 1)}
    else:
        state = {**state, "attn.weight": torch.ones(1)}
    path = root / "invalid.safetensors"
    save_checkpoint(state, path)
    constructor = Mock(side_effect=AssertionError("invalid architecture allocated"))
    monkeypatch.setattr(up, "MiniMaxH3LatentResizer3D", constructor)
    loader = loader_for(path, monkeypatch)
    with pytest.raises(ConstructionError, match="rank-5|attention"):
        loader.build_structure()
    assert not constructor.called


@pytest.mark.parametrize("kind", ["missing", "unexpected", "shape"])
def test_incomplete_sources_fail_before_forward(checkpoint, monkeypatch, unified, kind):
    state, _, root = checkpoint
    if kind == "missing":
        state.pop("conv_out.bias")
    elif kind == "unexpected":
        state["unexpected.weight"] = torch.ones(1)
    else:
        state["conv_out.bias"] = torch.zeros(1)
    path = root / "invalid.pth"
    save_checkpoint(state, path)
    loader = loader_for(path, monkeypatch)
    try:
        model, catalog = loader.build_structure()
        with pytest.raises((PreflightError, WriteError)):
            preflight = loader.preflight(catalog, None)
            storage = Storage(preflight.expected_manifest, ())
            loader.write(model, storage, Transaction(storage))
    finally:
        loader.close()


def test_old_torch_archive_is_not_eagerly_retried(checkpoint, monkeypatch, unified):
    state, _, root = checkpoint
    path = root / "old.pth"
    torch.save(state, path, _use_new_zipfile_serialization=False)
    loader = loader_for(path, monkeypatch)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unexpected eager load"))
    with pytest.raises(PreflightError):
        loader.build_structure()


def test_source_change_after_structure_is_rejected(checkpoint, monkeypatch, unified):
    state, _, root = checkpoint
    path = root / "weights.safetensors"
    save_checkpoint(state, path)
    loader = loader_for(path, monkeypatch)
    try:
        _, catalog = loader.build_structure()
        save_checkpoint({name: value + 1 for name, value in state.items()}, path)
        with pytest.raises(PreflightError, match="changed.*construction"):
            loader.preflight(catalog, None)
    finally:
        loader.close()
