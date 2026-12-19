# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Tests for the DiffusersPipelineLoader.
"""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from vllm.config.load import LoadConfig

import vllm_omni.diffusion.model_loader.diffusers_loader as loader_module
from vllm_omni.diffusion.config import get_current_diffusion_config, get_current_diffusion_config_or_none
from vllm_omni.diffusion.data import AttentionConfig, DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.host_weight_plan import (
    HostWeightPlan,
    HostWeightPlanResult,
    TensorBinding,
    build_checkpoint_binding_plan,
    build_checkpoint_mmap_plan,
)
from vllm_omni.diffusion.model_loader.host_weights import source_identity as source_identity_module
from vllm_omni.diffusion.models.helios import HeliosPipeline
from vllm_omni.diffusion.models.host_weight_contract import FinalLayoutModelContract
from vllm_omni.diffusion.offloader.module_collector import PipelineModules
from vllm_omni.diffusion.offloader.offload_plan import BackingKind, OffloadPlan
from vllm_omni.diffusion.registry import DiffusionModelRegistry, initialize_model
from vllm_omni.quantization.component_config import ComponentQuantizationConfig
from vllm_omni.transformers_utils.repo_utils import hf_api

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

model_path = "hf-internal-testing/tiny-helios-modular-pipe"


@pytest.fixture(scope="module")
def prefetch_helios_model():
    """Downloads the tiny helios model prior to running a test."""
    hf_api().snapshot_download(model_path)


@pytest.fixture(scope="function")
def mock_tp_group(mocker):
    """Mocks the tensor parallel group; this is needed to initialize the Helios model."""
    mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1)
    mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_rank", return_value=0)
    mock_group = mocker.MagicMock()
    mock_group.world_size = 1
    mock_group.rank_in_group = 0
    mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=mock_group)


class _DummyPipelineModel(nn.Module):
    def __init__(self, *, source_prefix: str):
        super().__init__()
        self.transformer = nn.Linear(2, 2, bias=False)
        self.vae = nn.Linear(2, 2, bias=False)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path="dummy",
                subfolder="transformer",
                revision=None,
                prefix=source_prefix,
                fall_back_to_pt=True,
            )
        ]

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                continue
            params[name].data.copy_(tensor.to(dtype=params[name].dtype))
            loaded.add(name)
        return loaded


class _HWRTransformer(nn.Module):
    host_weight_restore_contract = FinalLayoutModelContract(
        implementation_id="test-hwr-transformer",
        version="1",
    )

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(4, dtype=torch.float32).to(torch.bfloat16).reshape(2, 2))

    def validate_restored_host_weights(self):
        assert self.weight.dtype is torch.bfloat16


class _HWRPipeline(nn.Module):
    def __init__(self, source_root: Path):
        super().__init__()
        self.transformer = _HWRTransformer()
        self.load_count = 0
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(source_root),
                subfolder=None,
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]

    def load_weights(self, weights):
        loaded: set[str] = set()
        params = dict(self.named_parameters())
        for name, tensor in weights:
            if name in params:
                params[name].data.copy_(tensor.to(dtype=params[name].dtype))
                loaded.add(name)
        self.load_count += 1
        return loaded


def _loader_config(**overrides) -> SimpleNamespace:
    """Loader fields read directly; model and multithreading keep the doubles' previous load path."""
    fields = dict(
        model="",
        enable_multithread_weight_load=False,
        num_weight_load_threads=4,
        enable_broadcast_weight_load=False,
        hsdp_weight_load_strategy="full",
        host_weight_runtime_mode="disabled",
        lora_backend=LoRABackend.PEFT,
        lora_path=None,
        lora_scale=1.0,
        lora_application="runtime",
        diffusion_attention_config=AttentionConfig(),
        diffusion_attention_schedule=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _hwr_config(model: str | Path, root: Path, *, mode: str = "preferred") -> SimpleNamespace:
    return _loader_config(
        model=str(model),
        dtype=torch.bfloat16,
        host_weight_runtime_mode=mode,
        host_weight_runtime_root=str(root),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        lora_path=None,
        quantization_config=None,
        diffusion_attention_config=None,
        diffusion_attention_schedule=None,
        parallel_config=SimpleNamespace(
            use_hsdp=False,
            data_parallel_size=1,
            sequence_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            cfg_parallel_size=1,
            enable_expert_parallel=False,
            ulysses_degree=1,
            ring_degree=1,
            allgather_degree=1,
            ulysses_mode="strict",
        ),
    )


def _make_loader_with_weights(weight_names: list[str]) -> DiffusersPipelineLoader:
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    loader.counter_before_loading_weights = 0.0
    loader.counter_after_loading_weights = 0.0

    def _iter_weights(_model):
        for name in weight_names:
            yield name, torch.zeros((2, 2))

    loader.get_all_weights = _iter_weights  # type: ignore[assignment]
    return loader


@pytest.mark.parametrize(
    ("torchao_serialized", "suffix"),
    [(True, ".bin"), (False, ".pth")],  # torchao checkpoints, and plain state dicts such as Video Depth Anything's
)
def test_pytorch_checkpoints_use_pytorch_iterator(mocker, torchao_serialized, suffix):
    loader = _make_loader_with_weights([])
    if torchao_serialized:
        torchao_config = SimpleNamespace(get_name=lambda: "torchao", is_checkpoint_torchao_serialized=True)
        loader.quant_config = ComponentQuantizationConfig({"transformer": torchao_config})
    loader.load_config.pt_load_map_location = "cpu"
    files = [f"/weights/model-10{suffix}", f"/weights/model-2{suffix}"]
    resolve = mocker.patch.object(loader, "_prepare_weights", return_value=("/weights", files, False))
    pt_iterator = mocker.patch.object(
        loader_module,
        "pt_weights_iterator",
        return_value=iter([("block.weight", torch.ones(1))]),
    )
    safetensors_iterator = mocker.patch.object(loader_module, "safetensors_weights_iterator")
    multithread_iterator = mocker.patch.object(loader_module, "multi_thread_safetensors_weights_iterator")
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path="/weights",
        subfolder=None,
        revision=None,
        prefix="transformer.",
    )

    # If construction inspects the source, loading must consume the same resolved files.
    assert loader.prepare_source(source)[1] == files
    weights = list(loader._get_weights_iterator(source))
    resolve.assert_called_once()

    pt_iterator.assert_called_once_with(
        [f"/weights/model-2{suffix}", f"/weights/model-10{suffix}"],
        loader.load_config.use_tqdm_on_load,
        "cpu",
    )
    safetensors_iterator.assert_not_called()
    multithread_iterator.assert_not_called()
    assert weights[0][0] == "transformer.block.weight"
    assert torch.equal(weights[0][1], torch.ones(1))


def test_hwr_cold_publication_and_warm_restore_skip_ordinary_dit_loading(
    tmp_path: Path,
    monkeypatch,
):
    canonical_root = tmp_path / "canonical"
    canonical_root.mkdir()
    save_file(
        {"weight": torch.arange(4, dtype=torch.float32).to(torch.bfloat16).reshape(2, 2)},
        str(canonical_root / "model.safetensors"),
    )
    store_root = tmp_path / "hwr-store"
    hash_calls = 0
    original_sha256 = source_identity_module._sha256_file

    def counted_sha256(path: Path, state: object) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return original_sha256(path, state)  # type: ignore[arg-type]

    monkeypatch.setattr(source_identity_module, "_sha256_file", counted_sha256)

    def make_loader() -> tuple[DiffusersPipelineLoader, _HWRPipeline]:
        loader = DiffusersPipelineLoader(LoadConfig(), _hwr_config(canonical_root, store_root))
        pipeline = _HWRPipeline(canonical_root)
        monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: pipeline)
        return loader, pipeline

    cold_loader, cold_model = make_loader()
    cold = cold_loader.load_model(load_device="cpu", device=torch.device("cpu"))
    assert cold is cold_model
    assert cold_model.load_count == 1
    assert cold_loader._hwr_state is not None

    warm_loader, warm_model = make_loader()
    monkeypatch.setattr(
        warm_loader,
        "_process_weights_after_loading",
        lambda *args, **kwargs: pytest.fail("warm HWR restore re-entered byte-changing finalization"),
    )
    warm = warm_loader.load_model(load_device="cpu", device=torch.device("cpu"))

    assert warm is warm_model
    assert warm_model.load_count == 0
    assert torch.equal(warm_model.transformer.weight, cold_model.transformer.weight)
    from vllm_omni.diffusion.offloader.startup import take_offload_startup_state

    startup_state = take_offload_startup_state(warm)
    assert startup_state is not None
    warm_plan = startup_state.host_weight_plan
    assert warm_plan is not None
    assert warm_plan.lease_carrier is not None
    warm_plan.lease_carrier.close()
    assert hash_calls == 1
    assert len(tuple((store_root / "source-digests-v1" / "entries").glob("*.json"))) == 1


def test_maybe_fuse_distilled_lora_skips_when_lora_path_unset():
    cfg = _loader_config(
        lora_backend="distill",
        lora_path=None,
        lora_scale=1.0,
        dtype=torch.bfloat16,
        quantization_config=None,
        parallel_config=SimpleNamespace(use_hsdp=False),
    )
    loader = DiffusersPipelineLoader(LoadConfig(), cfg)

    model = nn.Module()
    model.load_lora_weights = MagicMock()

    loader._maybe_fuse_distilled_lora(model)

    model.load_lora_weights.assert_not_called()
    assert getattr(model, "lora_is_fused", False) is False


@pytest.mark.parametrize(
    ("lora_scale", "should_warn"),
    [(1.0, False), ([1.0, 1.5], True)],
)
def test_maybe_fuse_distilled_lora_fuses_when_not_warm_snapshot(lora_scale, should_warn, mocker):
    warning = mocker.patch.object(loader_module.logger, "warning")
    cfg = _loader_config(
        lora_backend=LoRABackend.DISTILL,
        lora_path="/path/to/lora.safetensors",
        lora_scale=lora_scale,
        dtype=torch.bfloat16,
        quantization_config=None,
        parallel_config=SimpleNamespace(use_hsdp=False),
    )
    loader = DiffusersPipelineLoader(LoadConfig(), cfg)
    loader._hwr_state = None

    model = nn.Module()
    model.load_lora_weights = MagicMock()

    loader._maybe_fuse_distilled_lora(model)

    model.load_lora_weights.assert_called_once_with("/path/to/lora.safetensors")
    assert getattr(model, "lora_is_fused", False) is True
    if should_warn:
        warning.assert_called_once_with("lora_scale > 1.0 may not take any effect when using distilled LoRA backend.")
    else:
        warning.assert_not_called()


def test_hwr_commit_failure_discards_model_and_reloads_without_hwr_or_mmap(tmp_path: Path, monkeypatch):
    from vllm_omni.diffusion.model_loader import diffusers_loader as loader_module

    loader = DiffusersPipelineLoader(LoadConfig(), _hwr_config(tmp_path, tmp_path / "store"))
    models: list[_DummyPipelineModel] = []

    def init_model(*args, **kwargs):
        del args, kwargs
        model = _DummyPipelineModel(source_prefix="transformer.")
        models.append(model)
        return model

    def commit_error(*args, **kwargs):
        del args, kwargs
        raise loader_module._HWRCommitError("restore commit failed")

    monkeypatch.setattr(loader, "_init_from_load_format", init_model)
    monkeypatch.setattr(loader, "_get_weight_sources", lambda _model: ())
    monkeypatch.setattr(loader, "_resolve_hwr", commit_error)
    monkeypatch.setattr(loader, "load_weights", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "_process_weights_after_loading", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda *args, **kwargs: None)

    recovered = loader.load_model(load_device="cpu", device=torch.device("cpu"))

    assert len(models) == 2
    assert recovered is models[1]
    assert loader.take_host_weight_plan() is None


def test_required_hwr_miss_fails_before_ordinary_loading_or_publication(
    tmp_path: Path,
    monkeypatch,
):
    canonical_root = tmp_path / "canonical"
    canonical_root.mkdir()
    save_file(
        {"weight": torch.arange(4, dtype=torch.float32).to(torch.bfloat16).reshape(2, 2)},
        str(canonical_root / "model.safetensors"),
    )
    loader = DiffusersPipelineLoader(
        LoadConfig(),
        _hwr_config(canonical_root, tmp_path / "empty-store", mode="required"),
    )
    pipeline = _HWRPipeline(canonical_root)
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: pipeline)

    with pytest.raises(RuntimeError, match="Host Weight Runtime resolution failed"):
        loader.load_model(load_device="cpu", device=torch.device("cpu"))

    assert pipeline.load_count == 0
    assert loader.take_host_weight_plan() is None


def _make_dlo_online_quant_config(dp_size: int = 2) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        quantization_config="fp8",
        parallel_config=DiffusionParallelConfig(
            data_parallel_size=dp_size,
            sequence_parallel_size=1,
        ),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )


@pytest.mark.parametrize(
    ("dist_offload", "use_allgather", "mode"),
    [
        (False, False, "preferred"),
        (True, True, "preferred"),
        (True, False, "disabled"),
    ],
)
def test_hwr_disabled_for_noneligible_dlo_paths_without_store_interaction(
    monkeypatch,
    tmp_path,
    dist_offload,
    use_allgather,
    mode,
):
    """Disabled and AllGather paths must never construct or probe HWR."""
    from vllm_omni.host_weight_runtime import HostWeightRuntime

    root = tmp_path / "must-not-be-touched"
    loader = DiffusersPipelineLoader(LoadConfig(), _hwr_config("dummy-model", root, mode=mode))
    model = _DummyPipelineModel(source_prefix="transformer.")
    modules = SimpleNamespace(dit_names=("transformer",), dits=(model.transformer,))

    def unexpected_store_construction(*args, **kwargs):
        raise AssertionError(f"HWR store interaction was not eligible: {args}, {kwargs}")

    monkeypatch.setattr(HostWeightRuntime, "from_config", unexpected_store_construction)
    assert (
        loader._resolve_hwr(
            model,
            modules,
            dist_offload=dist_offload,
            use_allgather=use_allgather,
            load_format="default",
            sources=tuple(model.weights_sources),
        )
        is None
    )
    assert not root.exists()


def test_required_hwr_rejects_a_model_without_a_restore_contract(tmp_path):
    loader = DiffusersPipelineLoader(
        LoadConfig(),
        _hwr_config("dummy-model", tmp_path / "store", mode="required"),
    )
    model = _DummyPipelineModel(source_prefix="transformer.")
    modules = SimpleNamespace(dit_names=("transformer",), dits=(model.transformer,))

    with pytest.raises(ValueError, match="restore contract"):
        loader._resolve_hwr(
            model,
            modules,
            dist_offload=True,
            use_allgather=False,
            load_format="default",
            sources=tuple(model.weights_sources),
        )


@pytest.mark.parametrize("offline", [False, True])
def test_prepare_weights_honors_component_index_and_explicit_override(tmp_path, mocker, offline):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    snapshot = tmp_path / "snapshot"
    transformer = snapshot / "transformer"
    transformer.mkdir(parents=True)
    indexed_files = [f"diffusion_pytorch_model-{index:05d}-of-00002.safetensors" for index in (1, 2)]
    stale_file = "diffusion_pytorch_model-00001-of-00008.safetensors"
    index_path = transformer / "diffusion_pytorch_model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {f"weight.{index}": filename for index, filename in enumerate(indexed_files)}})
    )
    for filename in indexed_files + [stale_file]:
        (transformer / filename).touch()

    mocker.patch.object(loader_mod.huggingface_hub.constants, "HF_HUB_OFFLINE", offline)

    def download_index(*, filename, **_kwargs):
        if filename == "transformer/diffusion_pytorch_model.safetensors.index.json":
            return str(index_path)
        raise loader_mod.huggingface_hub.errors.EntryNotFoundError(filename)

    hub_api = mocker.Mock()
    hub_api.hf_hub_download.side_effect = download_index
    mocker.patch.object(loader_mod, "hf_api", return_value=hub_api)
    indexed_download = mocker.patch.object(loader_mod, "download_weights_from_hf_specific", return_value=str(snapshot))
    generic_download = mocker.patch.object(loader_mod, "download_weights_from_hf", return_value=str(snapshot))

    loader = _make_loader_with_weights([])
    cache_dir = str(tmp_path / "cache")
    loader.load_config.download_dir = cache_dir
    folder, files, use_safetensors = loader._prepare_weights(
        "org/model",
        subfolder="transformer",
        revision="revision",
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )

    assert folder == str(transformer)
    assert [str(transformer / filename) for filename in indexed_files] == files
    assert use_safetensors
    assert hub_api.hf_hub_download.call_count == len(loader_mod.SAFETENSORS_INDEX_FILES)
    hub_api.hf_hub_download.assert_any_call(
        repo_id="org/model",
        filename="transformer/diffusion_pytorch_model.safetensors.index.json",
        cache_dir=cache_dir,
        revision="revision",
        local_files_only=offline,
    )
    indexed_download.assert_called_once_with(
        model_name_or_path="org/model",
        cache_dir=cache_dir,
        allow_patterns=[f"transformer/{filename}" for filename in indexed_files],
        revision="revision",
        ignore_patterns=loader.load_config.ignore_patterns,
        require_all=True,
    )

    _, override_files, _ = loader._prepare_weights(
        "org/model",
        subfolder="transformer",
        revision="revision",
        fall_back_to_pt=True,
        allow_patterns_overrides=[stale_file],
    )
    assert override_files == [str(transformer / stale_file)]
    generic_download.assert_called_once_with(
        "org/model",
        cache_dir,
        [stale_file],
        "revision",
        subfolder="transformer",
        ignore_patterns=loader.load_config.ignore_patterns,
    )


def test_prepare_local_weights_honors_component_index(tmp_path):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    indexed_file = "diffusion_pytorch_model-00001-of-00001.safetensors"
    stale_file = "diffusion_pytorch_model-00001-of-00008.safetensors"
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": indexed_file}})
    )
    for filename in (indexed_file, stale_file):
        (transformer / filename).touch()

    folder, files, use_safetensors = _make_loader_with_weights([])._prepare_weights(
        tmp_path,
        subfolder="transformer",
        revision=None,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )

    assert folder == str(transformer)
    assert files == [str(transformer / indexed_file)]
    assert use_safetensors


def test_prepare_local_bin_index_is_authoritative_and_safetensors_remains_preferred(tmp_path):
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    indexed_files = [f"diffusion_pytorch_model-{index:05d}-of-00002.bin" for index in (1, 2)]
    stale_file = "diffusion_pytorch_model-00001-of-00008.bin"
    (transformer / "diffusion_pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {f"weight.{index}": filename for index, filename in enumerate(indexed_files)}})
    )
    for filename in (*indexed_files, stale_file):
        (transformer / filename).touch()

    _, files, use_safetensors = _make_loader_with_weights([])._prepare_weights(
        tmp_path,
        subfolder="transformer",
        revision=None,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )

    assert files == [str(transformer / filename) for filename in indexed_files]
    assert not use_safetensors

    safetensors_file = "diffusion_pytorch_model.safetensors"
    (transformer / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": safetensors_file}})
    )
    (transformer / safetensors_file).touch()
    _, files, use_safetensors = _make_loader_with_weights([])._prepare_weights(
        tmp_path,
        subfolder="transformer",
        revision=None,
        fall_back_to_pt=True,
        allow_patterns_overrides=None,
    )

    assert files == [str(transformer / safetensors_file)]
    assert use_safetensors


def test_prepare_weights_rejects_polluted_offline_cache_without_index(tmp_path, mocker):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    snapshot = tmp_path / "snapshot"
    transformer = snapshot / "transformer"
    transformer.mkdir(parents=True)
    for shard_count in (4, 8):
        for shard in range(1, shard_count + 1):
            (transformer / f"diffusion_pytorch_model-{shard:05d}-of-{shard_count:05d}.safetensors").touch()

    mocker.patch.object(loader_mod.huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    hub_api = mocker.Mock()
    hub_api.hf_hub_download.side_effect = loader_mod.huggingface_hub.errors.EntryNotFoundError("index is not cached")
    mocker.patch.object(loader_mod, "hf_api", return_value=hub_api)
    mocker.patch.object(loader_mod, "download_weights_from_hf", return_value=str(snapshot))

    loader = _make_loader_with_weights([])
    with pytest.raises(ValueError, match="conflicting shard totals"):
        loader._prepare_weights(
            "org/model",
            subfolder="transformer",
            revision="revision",
            fall_back_to_pt=True,
            allow_patterns_overrides=None,
        )

    assert hub_api.hf_hub_download.call_count == len(loader_mod.SAFETENSORS_INDEX_FILES) + len(
        loader_mod.PT_INDEX_FILES
    )
    assert all(call.kwargs["local_files_only"] for call in hub_api.hf_hub_download.call_args_list)


def test_strict_check_only_validates_source_prefix_parameters():
    model = _DummyPipelineModel(source_prefix="transformer.")
    loader = _make_loader_with_weights(["transformer.weight"])

    # Should not require VAE parameters because they are outside weights_sources.
    loader.load_weights(model)


def test_strict_check_raises_when_source_parameters_are_missing():
    model = _DummyPipelineModel(source_prefix="transformer.")
    loader = _make_loader_with_weights([])

    with pytest.raises(ValueError, match="transformer.weight"):
        loader.load_weights(model)


def test_empty_source_prefix_keeps_full_model_strict_check():
    model = _DummyPipelineModel(source_prefix="")
    loader = _make_loader_with_weights(["transformer.weight"])

    with pytest.raises(ValueError, match="vae.weight"):
        loader.load_weights(model)


def test_safetensors_name_filter_yields_only_selected_tensors(tmp_path, monkeypatch):
    checkpoint = tmp_path / "diffusion_pytorch_model.safetensors"
    save_file(
        {
            "proj_in.weight": torch.zeros(2, 2),
            "audio_proj_in.weight": torch.ones(2, 2),
            "transformer_blocks.0.audio_ff.weight": torch.full((2, 2), 2.0),
            "transformer_blocks.0.audio_to_video_attn.weight": torch.full((2, 2), 3.0),
        },
        checkpoint,
    )
    od_config = _loader_config(
        enable_multithread_weight_load=True,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    monkeypatch.setattr(
        loader,
        "_prepare_weights",
        lambda *_args, **_kwargs: (tmp_path, [str(checkpoint)], True),
    )
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder=None,
        revision=None,
        prefix="transformer.",
        weight_name_patterns=("audio_*", "transformer_blocks.*.audio_ff.*"),
    )

    weights = list(loader._get_weights_iterator(source))

    assert [name for name, _tensor in weights] == [
        "transformer.audio_proj_in.weight",
        "transformer.transformer_blocks.0.audio_ff.weight",
    ]


def test_safetensors_directory_source_selects_model_file_from_package_root(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Exact allow patterns keep root package components isolated."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    selected_file = tmp_path / "model.safetensors"
    sibling_file = tmp_path / "ae.safetensors"
    selected_file.write_bytes(b"")
    sibling_file.write_bytes(b"")

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder=None,
        revision=None,
        fall_back_to_pt=True,
        allow_patterns_overrides=[selected_file.name, "*.safetensors"],
    )
    weight = torch.zeros(1)
    safetensors_iterator = MagicMock(return_value=iter([("weight", weight)]))
    hub_download = MagicMock()
    monkeypatch.setattr(loader_mod, "safetensors_weights_iterator", safetensors_iterator)
    monkeypatch.setattr(loader_mod, "download_weights_from_hf", hub_download)

    assert list(loader._get_weights_iterator(source)) == [("weight", weight)]

    safetensors_iterator.assert_called_once_with(
        [str(selected_file)],
        loader.load_config.use_tqdm_on_load,
        loader.load_config.safetensors_load_strategy,
    )
    hub_download.assert_not_called()


def test_remote_source_without_index_skips_empty_index_download(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A remote exact-file source must not request an empty index filename."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"")
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path="org/model",
        subfolder=None,
        revision=None,
        fall_back_to_pt=True,
        allow_patterns_overrides=[checkpoint.name],
    )
    weight = torch.zeros(1)
    index_resolver = MagicMock()
    hub_download = MagicMock(return_value=str(tmp_path))
    safetensors_iterator = MagicMock(return_value=iter([("weight", weight)]))
    monkeypatch.setattr(loader_mod, "maybe_download_from_modelscope", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loader, "_resolve_weight_index", index_resolver)
    monkeypatch.setattr(loader_mod, "download_weights_from_hf", hub_download)
    monkeypatch.setattr(loader_mod, "safetensors_weights_iterator", safetensors_iterator)

    assert list(loader._get_weights_iterator(source)) == [("weight", weight)]
    hub_download.assert_called_once()
    index_resolver.assert_not_called()


def test_safetensors_directory_source_uses_its_single_checkpoint(tmp_path, mocker):
    """A component directory with one checkpoint loads that checkpoint."""
    component_dir = tmp_path / "dit"
    component_dir.mkdir()
    checkpoint = component_dir / "component.safetensors"
    checkpoint.write_bytes(b"")

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(component_dir),
        subfolder="",
        revision=None,
        fall_back_to_pt=True,
    )
    safetensors_iterator = mocker.patch(
        "vllm_omni.diffusion.model_loader.diffusers_loader.safetensors_weights_iterator",
        return_value=iter([("weight", torch.zeros(1))]),
    )

    assert list(loader._get_weights_iterator(source)) == [("weight", torch.zeros(1))]

    safetensors_iterator.assert_called_once_with(
        [str(checkpoint)],
        loader.load_config.use_tqdm_on_load,
        loader.load_config.safetensors_load_strategy,
    )


def test_stream_online_quant_weights_offloads_layers_after_processing():
    from vllm.model_executor.model_loader.reload.layerwise import (
        get_layerwise_info,
    )

    events: list[str] = []

    class _OnlineQuantMethod:
        uses_meta_device = True

    class _TrackedLayer(nn.Linear):
        def __init__(self, name: str):
            super().__init__(2, 2, bias=False)
            self.name = name
            self.quant_method = _OnlineQuantMethod()
            get_layerwise_info(self).load_numel_total = self.weight.numel()

        def to(self, *args, **kwargs):
            events.append(self.name)
            return super().to(*args, **kwargs)

    class _StreamingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = _TrackedLayer("first")
            self.second = _TrackedLayer("second")

    model = _StreamingModel()
    weights = iter(
        [
            ("first.weight", torch.zeros((2, 2))),
            ("second.weight", torch.zeros((2, 2))),
        ]
    )
    streamed = DiffusersPipelineLoader._stream_online_quant_weights_to_cpu(model, weights)

    assert next(streamed)[0] == "first.weight"
    get_layerwise_info(model.first).reset()
    assert next(streamed)[0] == "second.weight"
    assert events == ["first"]

    get_layerwise_info(model.second).reset()
    with pytest.raises(StopIteration):
        next(streamed)
    assert events == ["first", "second"]


def test_online_quant_finalizes_padded_layers_without_accumulating(monkeypatch):
    from vllm.model_executor.model_loader.reload import layerwise

    resident: set[nn.Module] = set()
    finalized: set[nn.Module] = set()

    class _OnlineQuantMethod:
        uses_meta_device = True

    class _PaddedLayer(nn.Linear):
        def __init__(self):
            super().__init__(2, 3, bias=False)
            self.quant_method = _OnlineQuantMethod()
            info = layerwise.get_layerwise_info(self)
            info.load_numel_total = self.weight.numel()
            info.load_numel = 4  # The checkpoint omits two padding elements.

        def to(self, device):
            assert device == "cpu"
            assert self in finalized
            resident.remove(self)
            return super().to(device)

    model = nn.Sequential(_PaddedLayer(), _PaddedLayer(), _PaddedLayer())

    def finalize(module, model_config):
        assert model_config is None
        assert not resident, "previous deferred layer must be offloaded before the next"
        resident.add(module)
        finalized.add(module)
        layerwise.get_layerwise_info(module).reset()

    monkeypatch.setattr(layerwise, "finalize_layerwise_processing", finalize)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    DiffusersPipelineLoader._finalize_online_quant_weights_to_cpu(model)
    assert finalized == set(model)
    assert not resident


def test_online_quant_finalization_waits_for_buffered_weight_consumer(monkeypatch):
    from vllm.model_executor.model_loader.reload import layerwise

    class _BufferedModel(nn.Module):
        consumed = False

        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(2, 2, bias=False)
            self.layer.quant_method = SimpleNamespace(uses_meta_device=True)
            layerwise.get_layerwise_info(self.layer).load_numel_total = 6

        def load_weights(self, weights):
            buffered = list(weights)
            assert not self.consumed
            assert len(buffered) == 1
            self.layer.weight.data.copy_(buffered[0][1])
            layerwise.get_layerwise_info(self.layer).load_numel = 4
            self.consumed = True
            return None

    model = _BufferedModel()
    loader = _make_loader_with_weights(["weight"])
    finalized = []

    def finalize(layer, model_config):
        assert layer is model.layer and model_config is None
        assert model.consumed, "iterator exhaustion does not mean the consumer finished"
        finalized.append(layer)
        layerwise.get_layerwise_info(layer).reset()

    monkeypatch.setattr(layerwise, "finalize_layerwise_processing", finalize)
    loader.load_weights(model, stream_online_quant_to_cpu=True)
    assert finalized == [model.layer]


def test_process_weights_skips_completed_online_quant_layer(monkeypatch):
    from unittest.mock import Mock

    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload import layerwise

    class _TrackedLayer(nn.Linear):
        def __init__(self):
            super().__init__(2, 2, bias=False)
            self.to_calls: list[object] = []

        def to(self, *args, **kwargs):
            self.to_calls.append(args[0] if args else kwargs.get("device"))
            return super().to(*args, **kwargs)

    model = nn.Module()
    model.layer = _TrackedLayer()
    quant_method = Mock(spec=QuantizeMethodBase)
    quant_method.uses_meta_device = True
    model.layer.quant_method = quant_method
    model.layer._already_called_process_weights_after_loading = True
    finalize = Mock()
    monkeypatch.setattr(layerwise, "finalize_layerwise_processing", finalize)

    loader = _make_loader_with_weights([])
    loader._process_weights_after_loading(model, torch.device("cuda"))

    finalize.assert_called_once_with(model, model_config=None)
    quant_method.process_weights_after_loading.assert_not_called()
    assert model.layer.to_calls == []


def test_process_weights_scopes_to_the_requested_components(monkeypatch):
    """``only_modules`` must not drag mmap-planned components into the sweep.

    The plan-active load path finalizes a component it kept on the ordinary
    loader; a model-wide pass would move the mmap-planned components onto the
    target device, which defeats streaming (and raises on file-backed meta
    reservations).
    """
    from unittest.mock import Mock

    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload import layerwise

    model = nn.Module()
    model.text_encoder = nn.Module()
    model.text_encoder.q = nn.Linear(2, 2, bias=False)
    model.transformer = nn.Module()
    model.transformer.proj = nn.Linear(2, 2, bias=False)

    encoder_quant = Mock(spec=QuantizeMethodBase)
    encoder_quant.uses_meta_device = True
    model.text_encoder.quant_method = encoder_quant
    encoder_layer_quant = Mock(spec=QuantizeMethodBase)
    encoder_layer_quant.uses_meta_device = True
    model.text_encoder.q.quant_method = encoder_layer_quant
    dit_quant = Mock(spec=QuantizeMethodBase)
    dit_quant.uses_meta_device = True
    model.transformer.proj.quant_method = dit_quant
    finalize = Mock()
    monkeypatch.setattr(layerwise, "finalize_layerwise_processing", finalize)

    loader = _make_loader_with_weights([])
    loader._process_weights_after_loading(model, torch.device("cpu"), only_modules={"text_encoder"})

    encoder_quant.process_weights_after_loading.assert_called_once()
    encoder_layer_quant.process_weights_after_loading.assert_called_once()
    dit_quant.process_weights_after_loading.assert_not_called()
    finalize.assert_called_once_with(model, model_config=None)


class _ConfigAwareModel(nn.Module):
    def __init__(self, *, od_config):
        super().__init__()
        self.captured_config = get_current_diffusion_config()
        self.seen_config_during_init = get_current_diffusion_config_or_none()
        self.od_config = od_config


def test_initialize_model_sets_current_diffusion_config_during_model_construction(monkeypatch):
    import vllm_omni.diffusion.registry as registry_mod

    od_config = _loader_config(
        model_class_name="DummyPipeline",
        parallel_config=DiffusionParallelConfig(vae_patch_parallel_size=1, sequence_parallel_size=1),
        vae_use_slicing=False,
        vae_use_tiling=False,
    )

    monkeypatch.setattr(
        registry_mod.DiffusionModelRegistry,
        "_try_load_model_cls",
        staticmethod(lambda _name: _ConfigAwareModel),
    )
    monkeypatch.setattr(registry_mod, "_apply_sequence_parallel_if_enabled", lambda *_args, **_kwargs: None)

    model = initialize_model(od_config)

    assert model.captured_config is od_config
    assert model.seen_config_during_init is od_config
    assert get_current_diffusion_config_or_none() is None


def test_load_model_custom_pipeline_sets_current_diffusion_config(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    class _DeviceContext:
        def __init__(self, device_type: str):
            self.type = device_type

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        weight_transfer_config=None,
    )

    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader.load_weights = lambda model: None  # type: ignore[assignment]
    loader._process_weights_after_loading = lambda model, target_device: None  # type: ignore[assignment]

    monkeypatch.setattr(loader_mod, "resolve_obj_by_qualname", lambda _name: _ConfigAwareModel)
    monkeypatch.setattr(loader_mod.torch, "device", lambda _name: _DeviceContext("cpu"))

    model = loader.load_model(
        load_device="cpu",
        load_format="custom_pipeline",
        custom_pipeline_name="tests.dummy.ConfigAwarePipeline",
    )

    assert model.captured_config is od_config
    assert model.seen_config_during_init is od_config
    assert get_current_diffusion_config_or_none() is None


def test_dlo_transfers_loader_plan_and_skips_ordinary_weight_loading(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings={},
    )
    loaded_ordinary_weights = False

    def load_weights(_model):
        nonlocal loaded_ordinary_weights
        loaded_ordinary_weights = True

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = load_weights  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(plan),
    )

    assert loader.load_model(load_device="cpu") is model
    assert not loaded_ordinary_weights
    assert loader.take_host_weight_plan() is plan
    assert loader.take_host_weight_plan() is None


@pytest.mark.parametrize("independent_projection", [False, True])
def test_rank_local_offload_skips_incompatible_dlo_mmap_planning(monkeypatch, independent_projection):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.config import materialize_legacy_offload_flags

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        diffusion_offload_config={"mode": "layer", "components": ["dit"]},
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=False,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        pin_cpu_memory=True,
        model="unused",
    )
    if independent_projection:
        od_config.diffusion_offload_config["layer_options"] = {"dit": {"resident_layers": 1}}
    materialize_legacy_offload_flags(od_config)
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    if independent_projection:
        model.transformer.adaln_proj = nn.Linear(2, 2, bias=False)
        model._offload_plan = OffloadPlan(independently_managed_submodules=frozenset({"transformer.adaln_proj"}))
    calls: list[str] = []

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model: calls.append("load")  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: pytest.fail("this rank-local offload configuration must not plan DLO mmap"),
    )

    assert loader.load_model(load_device="cpu") is model
    assert calls == ["load", "process"]
    assert loader.take_host_weight_plan() is None


class _UnsupportedOnlineQuantMethod:
    uses_meta_device = True


def _compact_layer_offload_config(
    components: list[str],
    layer_options: dict[str, dict[str, str | int]],
) -> SimpleNamespace:
    return _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=False,
            tensor_parallel_size=1,
            data_parallel_size=2,
            sequence_parallel_size=1,
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        diffusion_offload_config={
            "mode": "layer",
            "components": components,
            "layer_options": layer_options,
        },
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=False,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        pin_cpu_memory=False,
        host_weight_runtime_mode="disabled",
        model="unused",
    )


def _stub_ordinary_loader(loader, model, monkeypatch, loader_mod) -> None:
    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model: None  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: None  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(None, "test fallback"),
    )


@pytest.mark.parametrize(
    ("model_class", "extra_component", "expected_device"),
    [
        ("MiniMaxH3Pipeline", None, "cpu"),
        ("MiniMaxH3ModularPipeline", None, "cpu"),
        ("MiniMaxH3DecoderPipeline", None, "cpu"),
        ("TestMiniMaxH3Alias", None, "cpu"),
        ("MiniMaxH3Pipeline", "transformer", "npu"),
        ("MiniMaxH3Pipeline", "text_encoder", "npu"),
        ("MiniMaxH3Pipeline", "default", "npu"),
        ("DummyPipeline", None, "npu"),
    ],
)
def test_video_vae_mxfp8_cpu_offload_load_device(
    tmp_path, monkeypatch, mocker, model_class, extra_component, expected_device
):
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    if model_class == "TestMiniMaxH3Alias":
        models = DiffusionModelRegistry.models
        monkeypatch.setitem(models, model_class, models["MiniMaxH3Pipeline"])

    quant = DiffusionMXFP8Config()
    components = {"video_vae": quant}
    if extra_component not in (None, "default"):
        components[extra_component] = quant
    quant_config = ComponentQuantizationConfig(
        components, default_config=quant if extra_component == "default" else None
    )
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name=model_class,
        dtype=torch.float32,
        quantization_config=quant_config,
        enable_cpu_offload=True,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    model = nn.Module()
    _stub_ordinary_loader(loader, model, monkeypatch, loader_module)
    load_weights = mocker.patch.object(loader, "load_weights")

    # Exercise the loader's routing on CPU without allocating an NPU tensor.
    device = mocker.Mock(spec=torch.device, type="npu")
    load_device = mocker.patch.object(loader_module, "torch", wraps=torch).device
    load_device.return_value = torch.device("cpu")

    assert loader.load_model(load_device="cpu", device=device) is model
    load_device.assert_called_once_with(expected_device)
    if expected_device == "cpu":
        load_weights.assert_called_once_with(model)
    else:
        load_weights.assert_called_once_with(model, stream_online_quant_to_cpu=True)
    assert loader.quant_config is quant_config


def test_text_encoder_allgather_rejects_unsupported_online_quantization(monkeypatch):
    config = _compact_layer_offload_config(
        ["text_encoder"],
        {"text_encoder": {"weight_transfer": "allgather"}},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    model = nn.Module()
    model.text_encoder = nn.Linear(2, 2, bias=False)
    model.text_encoder.quant_method = _UnsupportedOnlineQuantMethod()
    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="unsupported online methods: _UnsupportedOnlineQuantMethod"):
        loader.load_model(load_device="cpu")


def test_dit_allgather_ignores_unsupported_quantization_on_unselected_encoder(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    config = _compact_layer_offload_config(
        ["dit"],
        {"dit": {"weight_transfer": "allgather"}},
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.text_encoder = nn.Linear(2, 2, bias=False)
    model.text_encoder.quant_method = _UnsupportedOnlineQuantMethod()
    _stub_ordinary_loader(loader, model, monkeypatch, loader_mod)

    assert loader.load_model(load_device="cpu") is model


def test_rank_local_encoder_quantization_does_not_mark_dit_mmap_plan_online(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    config = _compact_layer_offload_config(
        ["dit", "text_encoder"],
        {
            "dit": {"weight_transfer": "allgather"},
            "text_encoder": {"weight_transfer": "rank-local"},
        },
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.text_encoder = nn.Linear(2, 2, bias=False)
    model.text_encoder.quant_method = _UnsupportedOnlineQuantMethod()
    planned_online_quantization: list[bool] = []

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model: None  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: None  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]

    def capture_plan(*_args, **kwargs):
        planned_online_quantization.append(kwargs["online_quantization"])
        return HostWeightPlanResult(None, "test fallback")

    monkeypatch.setattr(loader_mod, "build_checkpoint_mmap_plan", capture_plan)

    assert loader.load_model(load_device="cpu") is model
    assert planned_online_quantization == [False]


def test_dlo_plan_loads_component_sources_outside_planned_dit(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    class MixedSourceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.text_encoder = nn.Linear(2, 2, bias=False)
            self.weights_sources = (
                DiffusersPipelineLoader.ComponentSource("unused", None, None, prefix="transformer."),
                DiffusersPipelineLoader.ComponentSource("unused", None, None, prefix="text_encoder."),
            )
            self.loaded_weight_names: list[str] = []

        def load_weights(self, weights):
            self.loaded_weight_names = [name for name, _ in weights]
            return set(self.loaded_weight_names)

    model = MixedSourceModel()
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap",
        bindings={
            "transformer.weight": TensorBinding(
                checkpoint_key="weight",
                file_path="unused",
            )
        },
        planned_source_prefixes=frozenset({"transformer."}),
    )
    requested_prefixes: list[str] = []

    def get_weights(source, model=None):
        del model
        requested_prefixes.append(source.prefix)
        yield source.prefix + "weight", torch.ones(2, 2)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader._get_weights_iterator = get_weights  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(plan),
    )

    assert loader.load_model(load_device="cpu") is model
    assert requested_prefixes == ["text_encoder."]
    assert model.loaded_weight_names == ["text_encoder.weight"]
    assert loader.take_host_weight_plan() is plan


@pytest.mark.parametrize(
    ("application", "backing", "expected_calls"),
    [
        ("runtime", BackingKind.CHECKPOINT_MMAP, ["plan", "read", "load", "process"]),
        ("runtime", BackingKind.PINNED, ["read", "load", "process"]),
        ("startup-merge", BackingKind.CHECKPOINT_MMAP, ["prepare", "read", "load", "process"]),
        ("startup-merge", BackingKind.PINNED, ["prepare", "read", "load", "process"]),
    ],
)
def test_dlo_ordinary_loader_preserves_startup_fusion(monkeypatch, application, backing, expected_calls):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=None,
        lora_application=application,
        diffusion_attention_schedule=None,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    class StartupFusionPipeline(nn.Module):
        supports_startup_lora_fusion = True
        _offload_plan = OffloadPlan(component_backing={"transformer": backing})

    model = StartupFusionPipeline()
    model.transformer = nn.Linear(2, 2, bias=False)
    calls: list[str] = []

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]

    def get_weights(_model):
        calls.append("read")
        return iter([("transformer.weight", torch.ones_like(model.transformer.weight))])

    def load_weights(weights):
        calls.append("load")
        return {name for name, _ in weights}

    def plan_direct_weights(*_args, **_kwargs):
        calls.append("plan")
        return HostWeightPlanResult(None, "not direct-compatible")

    monkeypatch.setattr(loader, "get_all_weights", get_weights)
    monkeypatch.setattr(model, "prepare_startup_lora", lambda: calls.append("prepare"), raising=False)
    monkeypatch.setattr(model, "load_weights", load_weights, raising=False)
    monkeypatch.setattr(loader_mod, "build_checkpoint_mmap_plan", plan_direct_weights)

    assert loader.load_model(load_device="cpu") is model
    assert calls == expected_calls
    assert loader.take_host_weight_plan() is None


def test_dlo_fuses_startup_lora_before_offload_with_managed_adaln(monkeypatch):
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights

    from vllm_omni.diffusion.models.minimax_h3.startup_lora import MiniMaxH3StartupLoRA

    config = _compact_layer_offload_config(["dit"], {"dit": {"weight_transfer": "rank-local", "resident_layers": 1}})
    config.lora_application = "startup-merge"
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    base = torch.ones(2, 2)
    adaln = torch.eye(2)
    target = "transformer.proj"
    adapter = LoRAModel(1, 1, {target: LoRALayerWeights(target, 1, 1, torch.tensor([[1.0, 2.0]]), torch.ones(2, 1))})

    class StartupFusionPipeline(nn.Module):
        supports_startup_lora_fusion = True
        _offload_plan = OffloadPlan(independently_managed_submodules=frozenset({"transformer.adaln_proj"}))

        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.proj = nn.Linear(2, 2, bias=False)
            self.transformer.adaln_proj = nn.Linear(2, 2, bias=False)

        def prepare_startup_lora(self):
            self.fusion = MiniMaxH3StartupLoRA(adapter, 1.0)

        @torch.no_grad()
        def load_weights(self, weights):
            params = dict(self.named_parameters())
            loaded = set()
            for name, weight in weights:
                self.fusion.load_weight(name.removeprefix("transformer."), torch.Tensor.copy_, params[name], weight)
                loaded.add(name)
            self.fusion.validate()
            return loaded

    model = StartupFusionPipeline()
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(
        loader,
        "get_all_weights",
        lambda _model: iter([(f"{target}.weight", base), ("transformer.adaln_proj.weight", adaln)]),
    )
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda _model: None)
    monkeypatch.setattr(
        loader_module, "build_checkpoint_mmap_plan", lambda *_args, **_kwargs: pytest.fail("unexpected mmap plan")
    )
    attached = []
    attach = loader._attach_offload_startup_state

    def check_offload_startup_state(loaded_model):
        torch.testing.assert_close(loaded_model.transformer.proj.weight, torch.tensor([[2.0, 3.0], [2.0, 3.0]]))
        torch.testing.assert_close(loaded_model.transformer.adaln_proj.weight, adaln)
        attached.append(loaded_model)
        attach(loaded_model)

    monkeypatch.setattr(loader, "_attach_offload_startup_state", check_offload_startup_state)

    assert loader.load_model(load_device="cpu") is model
    assert attached == [model]
    assert loader.take_host_weight_plan() is None


@pytest.mark.parametrize("application", ["startup-merge", "runtime"])
def test_taomate_inherited_hook_does_not_enable_startup_fusion(mocker, application):
    from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline

    od_config = _loader_config(
        lora_application=application,
        quantization_config=None,
        parallel_config=DiffusionParallelConfig(),
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = TaoMateH3Pipeline.__new__(TaoMateH3Pipeline)
    nn.Module.__init__(model)
    prepare = mocker.patch.object(model, "prepare_startup_lora")
    read_weights = mocker.patch.object(loader, "get_all_weights", return_value=iter(()))
    load = mocker.patch.object(model, "load_weights", return_value=set())

    if application == "startup-merge":
        with pytest.raises(ValueError, match="startup-merge is not supported by TaoMateH3Pipeline"):
            loader.load_weights(model)
        read_weights.assert_not_called()
        load.assert_not_called()
    else:
        loader.load_weights(model)
        read_weights.assert_called_once_with(model)
        load.assert_called_once()
    prepare.assert_not_called()


def test_dlo_mmap_plan_with_distilled_lora_falls_back_to_ordinary_loader(monkeypatch):
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        lora_backend=LoRABackend.DISTILL,
        lora_path="/fake/lora.safetensors",
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.load_lora_weights = MagicMock()
    calls: list[str] = []

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model: calls.append("load")  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]

    assert loader.load_model(load_device="cpu") is model
    assert calls == ["load", "process"]
    assert model.load_lora_weights.call_count == 1
    assert loader.take_host_weight_plan() is None


def test_dlo_allgather_online_fp8_uses_ordinary_loader(monkeypatch):
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PerTensorOnlineLinearMethod,
    )

    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _make_dlo_online_quant_config()
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(Fp8PerTensorOnlineLinearMethod)
    model.transformer.quant_method.uses_meta_device = True
    calls: list[object] = []
    allowlist_models: list[nn.Module] = []

    original_allowlist_check = loader._unsupported_dlo_allgather_online_quant_methods

    def check_allowlist(candidate: nn.Module) -> tuple[str, ...]:
        allowlist_models.append(candidate)
        return original_allowlist_check(candidate)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    monkeypatch.setattr(loader, "_unsupported_dlo_allgather_online_quant_methods", check_allowlist)
    loader._request_offload_after_quant = lambda _model: 1  # type: ignore[method-assign]
    loader.load_weights = (  # type: ignore[method-assign]
        lambda _model, *, stream_online_quant_to_cpu=False: calls.append(("load", stream_online_quant_to_cpu))
    )
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )

    assert loader.load_model(load_device="cpu", device=torch.device("cpu")) is model
    assert allowlist_models == [model.transformer]
    assert calls == [("load", True), "process"]
    assert loader.take_host_weight_plan() is None


def test_dlo_allgather_online_int8_uses_ordinary_loader(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.quantization.int8_config import NPUInt8OnlineLinearMethod

    od_config = _make_dlo_online_quant_config()
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(NPUInt8OnlineLinearMethod)
    model.transformer.quant_method.uses_meta_device = True
    calls: list[object] = []
    allowlist_models: list[nn.Module] = []

    original_allowlist_check = loader._unsupported_dlo_allgather_online_quant_methods

    def check_allowlist(candidate: nn.Module) -> tuple[str, ...]:
        allowlist_models.append(candidate)
        return original_allowlist_check(candidate)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    monkeypatch.setattr(loader, "_unsupported_dlo_allgather_online_quant_methods", check_allowlist)
    loader._request_offload_after_quant = lambda _model: 1  # type: ignore[method-assign]
    loader.load_weights = (  # type: ignore[method-assign]
        lambda _model, *, stream_online_quant_to_cpu=False: calls.append(("load", stream_online_quant_to_cpu))
    )
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )

    assert loader.load_model(load_device="cpu", device=torch.device("cpu")) is model
    assert allowlist_models == [model.transformer]
    assert calls == [("load", True), "process"]
    assert loader.take_host_weight_plan() is None


def test_dlo_online_quant_group_size_one_skips_allgather_gate(monkeypatch):
    """A DLO group of one runs no weight collective, so an otherwise
    unvalidated online method must not be rejected by the AllGather gate."""

    class UnsupportedOnlineMethod:
        uses_meta_device = True

    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _make_dlo_online_quant_config(dp_size=1)
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = UnsupportedOnlineMethod()
    calls: list[object] = []
    allowlist_models: list[nn.Module] = []

    original_allowlist_check = loader._unsupported_dlo_allgather_online_quant_methods

    def check_allowlist(candidate: nn.Module) -> tuple[str, ...]:
        allowlist_models.append(candidate)
        return original_allowlist_check(candidate)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    monkeypatch.setattr(loader, "_unsupported_dlo_allgather_online_quant_methods", check_allowlist)
    loader._request_offload_after_quant = lambda _model: 1  # type: ignore[method-assign]
    loader.load_weights = (  # type: ignore[method-assign]
        lambda _model, *, stream_online_quant_to_cpu=False: calls.append(("load", stream_online_quant_to_cpu))
    )
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )

    assert loader.load_model(load_device="cpu", device=torch.device("cpu")) is model
    assert allowlist_models == []
    assert calls == [("load", True), "process"]


def test_dlo_allgather_rejects_unvalidated_online_quant_method(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    class UnsupportedOnlineMethod:
        uses_meta_device = True

    od_config = _make_dlo_online_quant_config()
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = UnsupportedOnlineMethod()

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )

    with pytest.raises(ValueError, match="per-tensor FP8, INT8, MXFP8, and MXFP4 linears"):
        loader.load_model(load_device="cpu")


def test_dlo_allgather_allows_unquantized_host_fallback():
    """Host-loaded unquantized fallback layers are plain contiguous bf16 —
    the same runtime layout DLO already shards on the ordinary path — so the
    allowlist must not reject them."""
    from vllm_omni.quantization.int8_config import UnquantizedHostLinearMethod

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(UnquantizedHostLinearMethod)

    assert DiffusersPipelineLoader._unsupported_dlo_allgather_online_quant_methods(model) == ()


def test_dlo_allgather_allows_online_mxfp4_vllm_method():
    from vllm_omni.quantization.mxfp4_config import VllmMxfp4OnlineLinearMethod

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(VllmMxfp4OnlineLinearMethod)

    assert DiffusersPipelineLoader._unsupported_dlo_allgather_online_quant_methods(model) == ()


def test_dlo_allgather_rejects_configurable_online_fp8_blocks():
    from vllm_omni.quantization.fp8_config import OnlineBlockFp8LinearMethod

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(OnlineBlockFp8LinearMethod)

    assert DiffusersPipelineLoader._unsupported_dlo_allgather_online_quant_methods(model) == (
        "OnlineBlockFp8LinearMethod",
    )


def test_dlo_load_model_keeps_host_fallback_on_cpu_through_post_load_sweep(monkeypatch, mocker):
    """Through load_model(): DLO + online quant must build the model inside
    load_unquantizable_fallback_on_cpu(), and the over-wide fallback weight
    must survive the post-load sweep (the _process_weights_after_loading pass
    plus model.to("cpu")) as the same host tensor it was loaded into — never
    bounced to the accelerator."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.quantization import int8_config
    from vllm_omni.quantization.int8_config import (
        NPU_QUANT_MATMUL_MAX_OUT_FEATURES,
        DiffusionInt8Config,
        NPUInt8OnlineLinearMethod,
        UnquantizedHostLinearMethod,
    )

    # Same stand-in as TestHostFallbackLoading: the eager fallback delegates to
    # UnquantizedLinearMethod, which reads the TP group.
    mock_group = mocker.Mock()
    mock_group.rank_in_group = 0
    mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1)
    mocker.patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_rank", return_value=0)
    mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=mock_group)

    od_config = _make_dlo_online_quant_config()
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    out_features = NPU_QUANT_MATMUL_MAX_OUT_FEATURES + 1
    built_with_ctx: list[bool] = []

    def copy_loader(param, loaded_weight, *args, **kwargs):
        param.data.copy_(loaded_weight)

    def build_model(*_args, **_kwargs):
        built_with_ctx.append(int8_config._LOAD_UNQUANTIZABLE_FALLBACK_ON_CPU.get())
        quant_config = DiffusionInt8Config(is_checkpoint_int8_serialized=False, activation_scheme="dynamic")
        method = NPUInt8OnlineLinearMethod(quant_config)
        layer = nn.Module()
        layer.quant_method = method
        method.create_weights(
            layer,
            input_size_per_partition=8,
            output_partition_sizes=[out_features],
            input_size=8,
            output_size=out_features,
            params_dtype=torch.bfloat16,
            weight_loader=copy_loader,
        )
        model = nn.Module()
        model.transformer = layer
        return model

    def load_weights(_model, **_kwargs):
        layer = _model.transformer
        loaded = torch.arange(out_features * 8, dtype=torch.float32).reshape(out_features, 8).to(torch.bfloat16)
        layer.weight.weight_loader(layer.weight, loaded)

    loader._init_from_load_format = build_model  # type: ignore[method-assign]
    loader.load_weights = load_weights  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )
    # Diffusion DiT models have no vLLM Attention layers, so the upstream
    # layerwise finalize is a no-op here; stub it to keep the real
    # _process_weights_after_loading sweep CPU-only.
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.layerwise.finalize_layerwise_processing",
        lambda *_args, **_kwargs: None,
    )

    model = loader.load_model(load_device="cpu", device=torch.device("cpu"))

    # Construction ran inside load_unquantizable_fallback_on_cpu(), so the
    # over-wide layer took the host-loading fallback...
    assert built_with_ctx == [True]
    assert type(model.transformer.quant_method) is UnquantizedHostLinearMethod
    # ...and the real post-load sweep skipped it via the fully-loaded flag and
    # model.to("cpu") left the loaded host tensor untouched.
    assert model.transformer._already_called_process_weights_after_loading
    assert model.transformer.weight.device.type == "cpu"
    expected = torch.arange(out_features * 8, dtype=torch.float32).reshape(out_features, 8).to(torch.bfloat16)
    assert torch.equal(model.transformer.weight, expected)


@pytest.mark.parametrize(("offload_after_quant", "ctx_expected"), [(True, True), (False, False)])
def test_hsdp_enters_host_fallback_context_only_when_offloading_after_quant(mocker, offload_after_quant, ctx_expected):
    """The HSDP path must apply the same host-fallback bound as the ordinary
    path: with a quant config it initializes on the accelerator, so the
    load_unquantizable_fallback_on_cpu() context is what keeps over-wide
    fallback weights off the device before sharding."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules
    from vllm_omni.quantization import int8_config

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
            hsdp_shard_layers=-1,
        ),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader.quant_config = object()

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    ctx_seen: list[bool] = []

    def build_model(*_args, **_kwargs):
        ctx_seen.append(int8_config._LOAD_UNQUANTIZABLE_FALLBACK_ON_CPU.get())
        return model

    loader._init_from_load_format = build_model  # type: ignore[method-assign]
    loader.load_weights = lambda _model: None  # type: ignore[method-assign]
    loader._process_weights_after_loading = lambda *_args: None  # type: ignore[method-assign]
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch(
        "vllm_omni.diffusion.quantization.hsdp_fp8.prepare_fp8_layers_for_fsdp",
        side_effect=lambda _model: None,
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: None,
    )

    loader._load_model_with_hsdp(torch.device("cpu"), offload_after_quant=offload_after_quant)

    assert ctx_seen == [ctx_expected]


def test_dlo_allgather_online_mxfp8_uses_ordinary_loader(monkeypatch):
    mxfp8_config = pytest.importorskip("vllm_omni.quantization.mxfp8_config")
    NPUMxfp8OnlineLinearMethod = mxfp8_config.NPUMxfp8OnlineLinearMethod

    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _make_dlo_online_quant_config()
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.quant_method = object.__new__(NPUMxfp8OnlineLinearMethod)
    model.transformer.quant_method.uses_meta_device = True
    calls: list[object] = []
    allowlist_models: list[nn.Module] = []

    original_allowlist_check = loader._unsupported_dlo_allgather_online_quant_methods

    def check_allowlist(candidate: nn.Module) -> tuple[str, ...]:
        allowlist_models.append(candidate)
        return original_allowlist_check(candidate)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    monkeypatch.setattr(loader, "_unsupported_dlo_allgather_online_quant_methods", check_allowlist)
    loader._request_offload_after_quant = lambda _model: 1  # type: ignore[method-assign]
    loader.load_weights = (  # type: ignore[method-assign]
        lambda _model, *, stream_online_quant_to_cpu=False: calls.append(("load", stream_online_quant_to_cpu))
    )
    loader._process_weights_after_loading = lambda *_args: calls.append("process")  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(
            None,
            "online quantization requires the ordinary loader",
        ),
    )

    assert loader.load_model(load_device="cpu", device=torch.device("cpu")) is model
    assert allowlist_models == [model.transformer]
    assert calls == [("load", True), "process"]
    assert loader.take_host_weight_plan() is None


def test_hsdp_processes_quantized_weights_before_sharding(mocker):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
            hsdp_shard_layers=-1,
        ),
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader.quant_config = object()

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))  # type: ignore[method-assign]
    loader._process_weights_after_loading = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, _device: events.append("process")
    )
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch(
        "vllm_omni.diffusion.quantization.hsdp_fp8.prepare_fp8_layers_for_fsdp",
        side_effect=lambda _model: events.append("prepare"),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    assert events == ["load", "process", "prepare", "shard"]


def test_hsdp_fuses_distilled_lora_before_sharding(mocker):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
            hsdp_shard_layers=-1,
        ),
        quantization_config=None,
        lora_backend="distill",
        lora_path="/path/to/lora.safetensors",
        lora_scale=1.0,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader.quant_config = None

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    model.load_lora_weights = mocker.Mock(side_effect=lambda path: events.append(f"fuse_lora:{path}"))

    loader._init_from_load_format = mocker.Mock(return_value=model)
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))
    loader._process_weights_after_loading = mocker.Mock(side_effect=lambda _model, _device: events.append("process"))
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    assert events == ["load", "fuse_lora:/path/to/lora.safetensors", "process", "shard"]
    assert getattr(model, "lora_is_fused", False) is True


def test_hsdp_fuses_multi_file_distilled_lora_wan22(mocker):
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
            hsdp_shard_layers=-1,
        ),
        quantization_config=None,
        lora_backend="distill",
        lora_path=["/path/to/high.safetensors", "/path/to/low.safetensors"],
        lora_scale=1.0,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader.quant_config = None

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer_2 = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    model.load_lora_weights = mocker.Mock(side_effect=lambda paths: events.append(f"fuse_lora:{paths}"))

    loader._init_from_load_format = mocker.Mock(return_value=model)
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))
    loader._process_weights_after_loading = mocker.Mock(side_effect=lambda _model, _device: events.append("process"))
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer, model.transformer_2],
            dit_names=["transformer", "transformer_2"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    assert events == [
        "load",
        "fuse_lora:['/path/to/high.safetensors', '/path/to/low.safetensors']",
        "process",
        "shard",
        "shard",
    ]
    assert getattr(model, "lora_is_fused", False) is True


def test_load_model_fuses_distilled_lora_non_hsdp(mocker):
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=False,
            tensor_parallel_size=1,
            data_parallel_size=1,
            sequence_parallel_size=1,
        ),
        enable_cpu_offload=False,
        quantization_config=None,
        diffusion_attention_schedule=None,
        lora_backend="distill",
        lora_path="/path/to/lora.safetensors",
        lora_scale=1.0,
        host_weight_runtime_mode="disabled",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader._force_canonical_load = True

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    model.load_lora_weights = mocker.Mock(side_effect=lambda path: events.append(f"fuse_lora:{path}"))

    loader._init_from_load_format = mocker.Mock(return_value=model)
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))
    loader._process_weights_after_loading = mocker.Mock(side_effect=lambda _model, _device: events.append("process"))
    loader._apply_skip_softmax_calibration = mocker.Mock()

    res = loader.load_model(load_device="cpu", device=torch.device("cpu"))

    assert res is model
    assert events == ["load", "fuse_lora:/path/to/lora.safetensors", "process"]
    assert getattr(model, "lora_is_fused", False) is True


def test_get_all_weights(prefetch_helios_model, mock_tp_group):
    """Ensure that get all weights on a tiny model resolves to nonempty weights."""
    od_config = OmniDiffusionConfig(
        model_class_name="HeliosPipeline",
        model=model_path,
    )
    loader = DiffusersPipelineLoader(
        load_config=LoadConfig(),
        od_config=od_config,
    )
    pipeline = HeliosPipeline(od_config=od_config)

    weights = list(loader.get_all_weights(pipeline))
    assert len(weights) > 0


def test_load_model(prefetch_helios_model, mock_tp_group):
    """Ensure that load model creates an instance of the expected pipeline class."""
    od_config = OmniDiffusionConfig(
        model_class_name="HeliosPipeline",
        model=model_path,
    )
    loader = DiffusersPipelineLoader(
        load_config=LoadConfig(),
        od_config=od_config,
    )
    model = loader.load_model(load_device="cpu")
    assert isinstance(model, HeliosPipeline)


def test_hsdp_broadcast_weight_load_rank0(mocker):
    """Ensure that on rank 0 with enable_broadcast_weight_load=True, weights are loaded, fused, and broadcast."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=4)
    mocker.patch("torch.distributed.get_rank", return_value=0)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=4,
            hsdp_shard_layers=-1,
        ),
        enable_broadcast_weight_load=True,
        lora_backend=LoRABackend.DISTILL,
        lora_path="/fake/lora.safetensors",
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))  # type: ignore[method-assign]
    loader._maybe_fuse_distilled_lora = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model: events.append("fuse")
    )
    loader._broadcast_model_weights = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, **_kwargs: events.append("broadcast")
    )
    loader._process_weights_after_loading = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, _device: events.append("process")
    )
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    assert events == ["load", "fuse", "broadcast", "process", "shard"]


def test_hsdp_config_carries_the_stage_shard_layer_count(mocker):
    """Dropping the kwarg reverts every deployment to full sharding with a green suite."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=4)
    mocker.patch("torch.distributed.get_rank", return_value=0)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=4,
            hsdp_shard_layers=18,
        ),
        enable_broadcast_weight_load=True,
        lora_backend=LoRABackend.DISTILL,
        lora_path="/fake/lora.safetensors",
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock()  # type: ignore[method-assign]
    loader._maybe_fuse_distilled_lora = mocker.Mock()  # type: ignore[method-assign]
    loader._broadcast_model_weights = mocker.Mock()  # type: ignore[method-assign]
    loader._process_weights_after_loading = mocker.Mock()  # type: ignore[method-assign]
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    seen: list[object] = []
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda _model, hsdp_config, **_kwargs: seen.append(hsdp_config),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    assert len(seen) == 1
    assert getattr(seen[0], "hsdp_shard_layers") == 18


def test_hsdp_broadcast_weight_load_rank_nonzero(mocker):
    """Ensure that on rank > 0 with enable_broadcast_weight_load=True, loading is skipped and broadcast is received."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=4)
    mocker.patch("torch.distributed.get_rank", return_value=1)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=4,
            hsdp_shard_layers=-1,
        ),
        enable_broadcast_weight_load=True,
        lora_backend=LoRABackend.DISTILL,
        lora_path="/fake/lora.safetensors",
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.load_lora_weights = mocker.Mock()  # type: ignore[assignment]
    events: list[str] = []

    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))  # type: ignore[method-assign]
    loader._maybe_fuse_distilled_lora = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model: events.append("fuse")
    )
    loader._broadcast_model_weights = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, **_kwargs: events.append("broadcast")
    )
    loader._process_weights_after_loading = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, _device: events.append("process")
    )
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    # Rank 1 should NOT call load_weights or _maybe_fuse_distilled_lora from disk
    assert "load" not in events
    assert "fuse" not in events
    assert events == ["broadcast", "process", "shard"]
    assert getattr(model, "lora_is_fused", False) is True


def test_broadcast_model_weights_invokes_dist_broadcast(mocker):
    broadcast_calls = []
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=0)
    mocker.patch("torch.distributed.get_backend", return_value="gloo")
    mocker.patch("torch.distributed.broadcast", side_effect=lambda tensor, src: broadcast_calls.append((tensor, src)))
    mocker.patch("torch.distributed.barrier")

    model = nn.Module()
    model.linear = nn.Linear(2, 2)
    model.register_buffer("buf", torch.tensor([1.0, 2.0]))
    model.register_buffer("int_buf", torch.tensor([1, 2, 3], dtype=torch.long))

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=True),
        enable_broadcast_weight_load=True,
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader._broadcast_model_weights(model, target_device=torch.device("cpu"), src_rank=0)

    # float32 tensors (linear.weight, linear.bias, buf) are coalesced into 1 bucket,
    # and int64 tensor (int_buf) is in a separate bucket -> 2 coalesced broadcast calls
    assert len(broadcast_calls) == 2
    assert all(src == 0 for _, src in broadcast_calls)


def test_broadcast_model_weights_receiver_copies_data(mocker):
    """Ensure receiver rank copies broadcasted flat tensor data into its model parameters/buffers."""
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=1)
    mocker.patch("torch.distributed.get_backend", return_value="gloo")
    mocker.patch("torch.distributed.barrier")

    # Simulate broadcast by filling the flat tensor with source values
    def mock_broadcast(tensor, src):
        if tensor.dtype == torch.float32:
            tensor.fill_(3.14)
        elif tensor.dtype == torch.long:
            tensor.fill_(42)

    mocker.patch("torch.distributed.broadcast", side_effect=mock_broadcast)

    model = nn.Module()
    model.linear = nn.Linear(2, 2)
    model.register_buffer("buf", torch.zeros(2))
    model.register_buffer("int_buf", torch.zeros(3, dtype=torch.long))

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=True),
        enable_broadcast_weight_load=True,
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader._broadcast_model_weights(model, target_device=torch.device("cpu"), src_rank=0)

    assert torch.allclose(model.linear.weight, torch.tensor(3.14))
    assert torch.allclose(model.linear.bias, torch.tensor(3.14))
    assert torch.allclose(model.buf, torch.tensor(3.14))
    assert torch.equal(model.int_buf, torch.tensor([42, 42, 42], dtype=torch.long))


def test_broadcast_model_weights_mixed_cpu_and_accelerator_devices(mocker):
    """Ensure that when some pipeline modules are on CPU (transformer) and others on accelerator (VAE/encoder),
    broadcasting normalizes tensors to CPU before concatenation and succeeds without device mismatch.
    """
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=0)
    mocker.patch("torch.distributed.get_backend", return_value="nccl" if dev.type == "cuda" else "gloo")
    mocker.patch("torch.distributed.broadcast")
    mocker.patch("torch.distributed.barrier")

    model = nn.Module()
    # Transformer parameters on CPU
    model.transformer = nn.Linear(4, 4)
    # VAE / Encoder parameters on accelerator
    model.vae = nn.Linear(4, 4).to(dev)
    model.text_encoder = nn.Linear(4, 4).to(dev)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=True),
        enable_broadcast_weight_load=True,
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    # Should not raise RuntimeError: Tensors must have same device
    loader._broadcast_model_weights(model, target_device=dev, src_rank=0)


def test_broadcast_model_weights_mixed_devices_receiver(mocker):
    """Ensure receiver rank with mixed CPU/accelerator tensors correctly receives broadcast data."""
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=1)
    mocker.patch("torch.distributed.get_backend", return_value="nccl" if dev.type == "cuda" else "gloo")
    mocker.patch("torch.distributed.barrier")

    def mock_broadcast(tensor, src):
        tensor.fill_(7.0)

    mocker.patch("torch.distributed.broadcast", side_effect=mock_broadcast)

    model = nn.Module()
    model.transformer = nn.Linear(2, 2)  # CPU
    model.vae = nn.Linear(2, 2).to(dev)  # Accelerator

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=True),
        enable_broadcast_weight_load=True,
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader._broadcast_model_weights(model, target_device=dev, src_rank=0)

    assert torch.allclose(model.transformer.weight, torch.tensor(7.0))
    assert torch.allclose(model.vae.weight, torch.tensor(7.0, device=dev))


@pytest.mark.parametrize("rank", [0, 1])
def test_hsdp_broadcast_weight_load_falls_back_when_online_quantization_enabled(mocker, rank):
    """Ensure that when online quantization is enabled, HSDP weight loading falls back to
    ordinary per-rank loading on all ranks rather than rank-0 broadcast.
    """
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=4)
    mocker.patch("torch.distributed.get_rank", return_value=rank)

    mock_quant_config = SimpleNamespace(
        is_checkpoint_quantized=False,
    )
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=4,
            hsdp_shard_layers=-1,
        ),
        enable_broadcast_weight_load=True,
        lora_backend=None,
        lora_path=None,
        quantization_config=mock_quant_config,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    events: list[str] = []

    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock(side_effect=lambda _model: events.append("load"))  # type: ignore[method-assign]
    loader._broadcast_model_weights = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, **_kwargs: events.append("broadcast")
    )
    loader._process_weights_after_loading = mocker.Mock(  # type: ignore[method-assign]
        side_effect=lambda _model, _device: events.append("process")
    )
    mocker.patch.object(
        loader_mod.ModuleDiscovery,
        "discover",
        return_value=PipelineModules(
            dits=[model.transformer],
            dit_names=["transformer"],
            vaes=[],
            encoders=[],
            encoder_names=[],
            resident_modules=[],
            resident_names=[],
        ),
    )
    mocker.patch.object(
        loader_mod,
        "apply_hsdp_to_model",
        side_effect=lambda *_args, **_kwargs: events.append("shard"),
    )

    loader._load_model_with_hsdp(torch.device("cpu"))

    # Both rank 0 and non-zero ranks MUST execute ordinary load_weights, not broadcast
    assert "load" in events
    assert "broadcast" not in events
    assert events == ["load", "process", "shard"]


def _mp_worker_online_quant(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _MockOnlineQuantModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4)
                self.load_called = False

            def load_weights(self, weights):
                self.load_called = True
                return {"transformer.weight", "transformer.bias"}

        mock_quant_config = SimpleNamespace(is_checkpoint_quantized=False)
        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=True,
                hsdp_replicate_size=1,
                hsdp_shard_size=world_size,
                hsdp_shard_layers=-1,
            ),
            enable_broadcast_weight_load=True,
            lora_backend=None,
            lora_path=None,
            quantization_config=mock_quant_config,
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _MockOnlineQuantModel()
        loader._init_from_load_format = lambda *args, **kwargs: model  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *args, **kwargs: None  # type: ignore[method-assign]

        with (
            patch.object(
                loader_module.ModuleDiscovery,
                "discover",
                return_value=PipelineModules(
                    dits=[model.transformer],
                    dit_names=["transformer"],
                    vaes=[],
                    encoders=[],
                    encoder_names=[],
                    resident_modules=[],
                    resident_names=[],
                ),
            ),
            patch.object(loader_module, "apply_hsdp_to_model", return_value=None),
        ):
            loader._load_model_with_hsdp(torch.device("cpu"))

        if model.load_called:
            with open(os.path.join(temp_dir, f"rank_{rank}_success.flag"), "w") as f:
                f.write("ok")
        # Keep successful ranks alive until every peer has finished initialization/loading.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_hsdp_broadcast_weight_load_online_quant_multiprocess():
    """Multi-process regression test verifying that with online quantization and broadcast enabled,
    all ranks fall back to independent load_weights in parallel processes without hanging.
    """
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as temp_dir:
        rendezvous = f"file://{os.path.join(temp_dir, 'gloo-rendezvous')}"
        world_size = 2
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            mp.spawn(
                _mp_worker_online_quant,
                args=(world_size, rendezvous, temp_dir),
                nprocs=world_size,
                join=True,
            )
        assert os.path.exists(os.path.join(temp_dir, "rank_0_success.flag"))
        assert os.path.exists(os.path.join(temp_dir, "rank_1_success.flag"))


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("block_load_opt_in", [False, True])
def test_pre_sharded_hsdp_strategy_dispatches_without_using_full_loader(mocker, quantized, block_load_opt_in):
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy

    od_config = _loader_config(
        dtype=torch.float32,
        hsdp_weight_load_strategy="pre_sharded",
        lora_path=None,
        quantization_config=object() if quantized else None,
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=2,
            hsdp_shard_layers=-1,
        ),
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer._hsdp_pre_sharded_block_load = block_load_opt_in
    discovered = PipelineModules(
        dits=[model.transformer],
        dit_names=["transformer"],
        vaes=[],
        encoders=[],
        encoder_names=[],
        resident_modules=[],
        resident_names=[],
    )
    device = torch.device("cpu")
    hsdp_config = HSDPInferenceConfig(enabled=True, hsdp_shard_size=2, param_dtype=torch.float32)
    mocker.patch.object(loader, "_init_from_load_format", return_value=model)
    mocker.patch.object(loader, "load_weights", side_effect=AssertionError("full loader must not run"))
    mocker.patch.object(loader_module.ModuleDiscovery, "discover", return_value=discovered)
    direct_load = mocker.patch.object(loader, "_load_model_with_pre_sharded_hsdp", return_value=model)
    block_load = mocker.patch.object(checkpoint_load_proxy, "load_with_checkpoint_proxies")

    if quantized and not block_load_opt_in:
        with pytest.raises(ValueError, match="does not support quantization for models without"):
            loader._load_model_with_hsdp(device)
    else:
        assert loader._load_model_with_hsdp(device) is model

    if block_load_opt_in:
        block_load.assert_called_once_with(loader, model, discovered, hsdp_config, device)
    else:
        block_load.assert_not_called()
    if not quantized and not block_load_opt_in:
        direct_load.assert_called_once_with(model, discovered, hsdp_config, device)
    else:
        direct_load.assert_not_called()


def test_block_local_pre_sharded_rejects_partial_hsdp_before_source_planning() -> None:
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy

    model = nn.Module()
    model.transformer = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model.transformer._hsdp_pre_sharded_block_load = True
    model.transformer._shard_layer_limit = 1
    model.transformer._is_sharded_block = lambda name, _module: name == "0"
    model.transformer._hsdp_shard_conditions = [model.transformer._is_sharded_block]
    model.transformer._hsdp_ignored_modules = ["1"]
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )
    config = HSDPInferenceConfig(enabled=True, hsdp_shard_size=2, hsdp_shard_layers=1)
    loader = _make_loader_with_weights([])

    with patch.object(checkpoint_load_proxy, "_plan_checkpoint_groups") as plan_groups:
        with pytest.raises(ValueError, match="Partial HSDP is unsupported with block-local pre_sharded"):
            checkpoint_load_proxy.load_with_checkpoint_proxies(loader, model, discovered, config, torch.device("cpu"))
        plan_groups.assert_not_called()


def test_pre_sharded_hsdp_rejects_tensor_transform():
    def transform(tensor):
        return tensor.transpose(-2, -1)

    load_plan = SimpleNamespace(
        bindings={
            "transformer.weight": TensorBinding(
                checkpoint_key="weight",
                file_path="model.safetensors",
                transform=transform,
            )
        }
    )

    with pytest.raises(ValueError, match="tensor transforms are unsupported"):
        DiffusersPipelineLoader._validate_pre_sharded_hsdp_bindings(load_plan)


def test_pre_sharded_hsdp_accepts_direct_safetensors_binding():
    load_plan = SimpleNamespace(
        bindings={
            "transformer.weight": TensorBinding(
                checkpoint_key="weight",
                file_path="model.safetensors",
            )
        }
    )

    DiffusersPipelineLoader._validate_pre_sharded_hsdp_bindings(load_plan)


def test_pre_sharded_hsdp_uses_fsdp_destination_directly():
    target = torch.empty(8, 4, 3)
    load_plan = SimpleNamespace(
        bindings={
            "transformer.weight": TensorBinding(
                checkpoint_key="source_weight",
                file_path="transformer/model.safetensors",
            )
        }
    )

    checkpoint_states, local_bytes = DiffusersPipelineLoader._prepare_pre_sharded_checkpoint_states(
        load_plan,
        {"transformer.weight": target},
    )
    checkpoint_target = checkpoint_states[Path("transformer")]["source_weight"]

    assert checkpoint_target is target
    assert checkpoint_target.shape == (8, 4, 3)
    assert checkpoint_target.device.type == "cpu"
    assert checkpoint_target.untyped_storage().data_ptr() == target.untyped_storage().data_ptr()
    assert local_bytes == target.numel() * target.element_size()


def test_pre_sharded_hsdp_checkpoint_writes_runtime_storage_directly():
    runtime_target = torch.empty(2, 3)
    load_plan = SimpleNamespace(
        bindings={
            "transformer.weight": TensorBinding(
                checkpoint_key="source_weight",
                file_path="transformer/model.safetensors",
            )
        }
    )
    checkpoint_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    checkpoint_states, _ = DiffusersPipelineLoader._prepare_pre_sharded_checkpoint_states(
        load_plan,
        {"transformer.weight": runtime_target},
    )
    checkpoint_states[Path("transformer")]["source_weight"].copy_(checkpoint_tensor)

    assert torch.equal(runtime_target, checkpoint_tensor)


def test_pre_sharded_hsdp_rejects_duplicate_checkpoint_destinations():
    binding = TensorBinding(checkpoint_key="weight", file_path="transformer/model.safetensors")
    load_plan = SimpleNamespace(
        bindings={
            "transformer.first": binding,
            "transformer.second": binding,
        }
    )

    with pytest.raises(ValueError, match="multiple runtime tensors"):
        DiffusersPipelineLoader._prepare_pre_sharded_checkpoint_states(
            load_plan,
            {"transformer.first": torch.empty(2, 3), "transformer.second": torch.empty(2, 3)},
        )


def test_pre_sharded_hsdp_managed_module_traversal_is_child_first_and_skips_nested_roots():
    root = nn.Module()
    root.left = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    root.right = nn.Sequential(nn.Linear(2, 2), nn.ReLU())

    names = {module: name or "root" for name, module in root.named_modules()}
    modules = DiffusersPipelineLoader._hsdp_managed_modules_post_order(
        root,
        nested_hsdp_roots={root.left},
    )

    assert [names[module] for module in modules] == ["right.0", "right.1", "right", "root"]


@pytest.mark.parametrize("checkpoint_key", ["renamed", "unexpected"])
def test_hsdp_checkpoint_plan_honors_remap_and_rejects_missing(tmp_path, checkpoint_key, monkeypatch):
    import vllm_omni.diffusion.model_loader.host_weight_plan as plan_mod

    monkeypatch.setattr(plan_mod, "get_direct_mmap_adapter", lambda _model: None)

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)

        @staticmethod
        def remap_checkpoint_key(name):
            return "transformer.weight" if name == "transformer.renamed" else name

    checkpoint = tmp_path / "model.safetensors"
    save_file({checkpoint_key: torch.ones(2, 2)}, str(checkpoint))
    source = SimpleNamespace(
        model_or_path=str(tmp_path),
        subfolder=None,
        revision=None,
        prefix="transformer.",
    )
    model = Pipeline()
    result = build_checkpoint_binding_plan(
        model,
        dit_modules=(("transformer", model.transformer),),
        sources=(source,),
        model_path=None,
        tensor_parallel_size=1,
        online_quantization=False,
    )

    if checkpoint_key == "renamed":
        assert result.plan is not None
        assert result.plan.bindings["transformer.weight"].checkpoint_key == "renamed"
    else:
        assert result.plan is None
        assert "no checkpoint binding" in result.fallback_reason


@pytest.mark.parametrize(
    "dtype,missing,optional_in_checkpoint,late_fp8",
    [
        (torch.bfloat16, False, False, False),
        (torch.float32, False, False, False),
        (torch.float8_e4m3fn, False, False, False),
        (torch.float32, True, False, False),
        (torch.bfloat16, False, True, False),
        (torch.bfloat16, False, False, True),
    ],
)
def test_checkpoint_proxies_load_then_process_then_shard(
    tmp_path, monkeypatch, mocker, dtype, missing, optional_in_checkpoint, late_fp8
):
    from vllm_omni.diffusion.distributed import hsdp as hsdp_module
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module
    from vllm_omni.diffusion.models.utils import release_module_parameters_to_meta
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.blocks = nn.ModuleList([nn.Linear(16, 16, bias=False, device="meta") for _ in range(2)])
    for layer in model.transformer.blocks:
        layer.weight = nn.Parameter(torch.empty(16, 16, dtype=dtype, device="meta"), requires_grad=False)
        layer.mul_scale = nn.Parameter(torch.ones(1), requires_grad=False)
        layer.mul_scale.is_checkpoint_optional = True
        release_module_parameters_to_meta(layer)
        assert layer.weight.is_meta
        torch.testing.assert_close(layer.mul_scale, torch.ones(1))
    model.transformer.blocks[0].norm = nn.LayerNorm(16, device="meta")
    model.transformer.gain = nn.Parameter(torch.empty((), device="meta"), requires_grad=False)
    cached = torch.tensor([3.0])
    model.transformer.register_buffer("cached", cached, persistent=False)
    custom_loads = {}

    def load_group(module, weights):
        weights = list(weights)
        custom_loads[module] = {name for name, _ in weights}
        return proxy_module.AutoWeightsLoader(module).load_weights(weights)

    # Exercise custom block/root dispatch, leaving block 1 on the fallback path.
    for module in (model.transformer.blocks[0], model.transformer):
        module.load_weights = mocker.Mock(side_effect=lambda weights, module=module: load_group(module, weights))
    model.load_weights = mocker.Mock(side_effect=AssertionError("Must not invoke the full-pipeline loader"))
    model.transformer._hsdp_shard_conditions = [lambda name, _: name.startswith("blocks.") and name.count(".") == 1]
    model.transformer._hsdp_pre_sharded_block_load = True
    model.transformer._hsdp_ignored_modules = ["blocks.0.norm"]
    model.weights_sources = [DiffusersPipelineLoader.ComponentSource(str(tmp_path), None, None, prefix="transformer.")]
    model.convert_checkpoint_tensor = lambda name, tensor: tensor.t() if name.endswith("weight") else tensor
    source = (torch.arange(256).reshape(16, 16) % 13).to(dtype)
    tensors = {
        "gain": torch.tensor(0.5),
        "blocks.0.weight": source,
        "blocks.0.norm.weight": torch.full((16,), 2.0),
        "blocks.0.norm.bias": torch.full((16,), 0.25),
    }
    if not missing:
        tensors["blocks.1.weight"] = source.clone()
    if optional_in_checkpoint:
        tensors.update({f"blocks.{index}.mul_scale": torch.full((1,), 2.0) for index in range(2)})
    save_file(tensors, str(tmp_path / "model.safetensors"))
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=str(tmp_path)))
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )
    hsdp_config = HSDPInferenceConfig(enabled=True, hsdp_shard_size=1)
    monkeypatch.setattr(hsdp_module, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(hsdp_module, "_create_hsdp_mesh", lambda **kwargs: object())
    monkeypatch.setattr(hsdp_module, "current_omni_platform", SimpleNamespace(device_type="cpu"))
    prepare = mocker.spy(proxy_module, "prepare_hsdp_shard_context")
    real_policies = []
    processed = set()
    root_events = []
    model.transformer.post_load_weights = lambda: root_events.append("post_load")
    model.transformer.validate_loaded_weights = lambda loaded: root_events.append("validate")

    def process(group, device, *, modules_to_process):
        for layer in modules_to_process:
            if isinstance(layer, nn.Linear):
                assert layer not in processed
                torch.testing.assert_close(layer.weight.float(), source.float().t())
                torch.testing.assert_close(layer.mul_scale, torch.full((1,), 2.0 if optional_in_checkpoint else 1.0))
                # Native postprocessing may freely replace Parameters and add
                # derived scalars because this real layer is not yet sharded.
                layer.weight = nn.Parameter(layer.weight.detach().clone(), requires_grad=False)
                # Groups visit block 1 before block 0; introduce FP8 only later.
                if late_fp8 and layer is model.transformer.blocks[0]:
                    layer.weight = nn.Parameter(layer.weight.to(torch.float8_e4m3fn), requires_grad=False)
                layer.backend_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
                processed.add(layer)

    monkeypatch.setattr(loader, "_process_weights_after_loading", process)

    def fully_shard(module, **kwargs):
        if isinstance(module, proxy_module._CheckpointProxy):
            assert all(tensor.is_meta for tensor in module.parameters())
        else:
            proxy_context = prepare.spy_return
            assert kwargs["mesh"] is proxy_context.hsdp_kwargs["mesh"]
            policy = kwargs["mp_policy"]
            real_policies.append(policy)
            assert policy is not proxy_context.hsdp_kwargs["mp_policy"]
            has_fp8 = any(param.dtype == torch.float8_e4m3fn for param in model.transformer.parameters())
            assert policy.param_dtype == (None if has_fp8 else torch.bfloat16)
            assert kwargs["ignored_params"] <= set(module.parameters())
            if module is model.transformer:
                assert root_events == ["post_load", "validate"]
                root_events.append("shard")
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    assert layer in processed
                    assert layer.backend_scale in kwargs["ignored_params"]
                    if layer is model.transformer.blocks[0]:
                        assert set(layer.norm.parameters()) <= kwargs["ignored_params"]
                        assert layer.weight not in kwargs["ignored_params"]

    monkeypatch.setattr(hsdp_module, "fully_shard", fully_shard)
    monkeypatch.setattr(proxy_module._CheckpointProxy, "unshard", lambda self: None, raising=False)

    proxy_storages = []

    def reshard(proxy):
        # Freeing/reusing a proxy must not invalidate the real layer's weights.
        for tensor in (*proxy.parameters(), *proxy.buffers()):
            tensor.zero_()
            proxy_storages.append(tensor.untyped_storage())

    monkeypatch.setattr(proxy_module._CheckpointProxy, "reshard", reshard, raising=False)
    read = mocker.spy(proxy_module, "dcp_load")
    if missing:
        with pytest.raises(ValueError, match="did not load all tensors"):
            proxy_module.load_with_checkpoint_proxies(loader, model, discovered, hsdp_config, torch.device("cpu"))
        # The first group has no checkpoint tensors, so its proxy owns no storage.
        assert not proxy_storages
        return
    proxy_module.load_with_checkpoint_proxies(loader, model, discovered, hsdp_config, torch.device("cpu"))
    assert proxy_storages and all(storage.nbytes() == 0 for storage in proxy_storages)
    read.assert_called_once()
    prepare.assert_called_once()
    assert len(real_policies) == 3
    assert len({id(policy) for policy in real_policies}) == 3
    if late_fp8:
        assert [policy.param_dtype for policy in real_policies] == [torch.bfloat16, None, None]
    assert processed == set(model.transformer.blocks)
    for layer in model.transformer.blocks:
        torch.testing.assert_close(layer.weight.float(), source.float().t())
    norm = model.transformer.blocks[0].norm
    torch.testing.assert_close(norm.weight, tensors["blocks.0.norm.weight"])
    torch.testing.assert_close(norm.bias, tensors["blocks.0.norm.bias"])
    assert model.transformer.gain.item() == 0.5
    assert model.transformer.cached is cached
    model.load_weights.assert_not_called()
    model.transformer.load_weights.assert_called_once()
    model.transformer.blocks[0].load_weights.assert_called_once()
    assert custom_loads[model.transformer] == {"gain"}
    assert custom_loads[model.transformer.blocks[0]] == (
        {"weight", "norm.weight", "norm.bias"} | ({"mul_scale"} if optional_in_checkpoint else set())
    )
    assert root_events == ["post_load", "validate", "shard"]
    assert not model.transformer.training


@pytest.mark.parametrize("missing_scale", [False, True])
def test_checkpoint_proxies_apply_component_adapter_before_conversion(tmp_path, monkeypatch, mocker, missing_scale):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    from vllm_omni.diffusion.distributed import hsdp as hsdp_module
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module
    from vllm_omni.diffusion.model_loader.checkpoint_adapters import ModelOptFp8CheckpointAdapter
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.blocks = nn.ModuleList(
                [nn.Linear(2, 2, bias=False, dtype=torch.bfloat16, device="meta") for _ in range(2)]
            )
            self.transformer._hsdp_shard_conditions = [lambda name, _: name in {"blocks.0", "blocks.1"}]
            self.transformer._hsdp_pre_sharded_block_load = True

        @staticmethod
        def remap_checkpoint_key(name):
            # Runtime names must not be sent through a non-idempotent remapper again.
            if name.startswith("transformer.orig."):
                return name.replace("transformer.orig.", "transformer.blocks.", 1)
            return None

    model = Pipeline()
    model.weights_sources = [DiffusersPipelineLoader.ComponentSource(str(tmp_path), None, None, prefix="transformer.")]
    quant_config = ModelOptFp8Config("FP8", True, None, [])
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=str(tmp_path)))
    loader.quant_config = ComponentQuantizationConfig({"transformer": quant_config})
    fp8_weight = torch.tensor([[2.0, -4.0], [1.0, 3.0]]).to(torch.float8_e4m3fn)
    weights = {f"orig.{index}.weight": fp8_weight.clone() for index in range(2)}
    scales = {f"orig.{index}.input_scale": torch.tensor([2.0]) for index in range(2)}
    scales.update({f"orig.{index}.weight_scale": torch.tensor([0.5 / (index + 1)]) for index in range(2)})
    if missing_scale:
        del scales["orig.1.weight_scale"]
    # The adapter must see all tensors from one component, not one physical file.
    weight_map = {}
    for filename, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
        save_file(tensors, str(tmp_path / filename))
        weight_map.update(dict.fromkeys(tensors, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    expected = {
        f"transformer.blocks.{index}.weight": fp8_weight.to(torch.bfloat16) * (0.5 / (index + 1)) for index in range(2)
    }
    converted = []
    processed = set()

    def convert(name, tensor):
        assert name in {"transformer.blocks.0.weight", "transformer.blocks.1.weight"}
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, expected[name])
        converted.append(name)
        return tensor.t()

    model.convert_checkpoint_tensor = convert
    expected_blocks = {
        block: expected[f"transformer.blocks.{index}.weight"].t()
        for index, block in enumerate(model.transformer.blocks)
    }

    def process(group, device, *, modules_to_process):
        for module in modules_to_process:
            if isinstance(module, nn.Linear):
                torch.testing.assert_close(module.weight, expected_blocks[module])
                processed.add(module)

    def fully_shard(module, **kwargs):
        if isinstance(module, nn.Linear):
            assert module in processed
            torch.testing.assert_close(module.weight, expected_blocks[module])

    monkeypatch.setattr(loader, "_process_weights_after_loading", process)
    monkeypatch.setattr(hsdp_module, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(hsdp_module, "_create_hsdp_mesh", lambda **kwargs: object())
    monkeypatch.setattr(hsdp_module, "current_omni_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(hsdp_module, "fully_shard", fully_shard)
    monkeypatch.setattr(proxy_module._CheckpointProxy, "unshard", lambda self: None, raising=False)
    monkeypatch.setattr(proxy_module._CheckpointProxy, "reshard", lambda self: None, raising=False)
    adapter_selection = mocker.spy(loader, "_get_checkpoint_adapter")
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )
    args = (loader, model, discovered, HSDPInferenceConfig(enabled=True, hsdp_shard_size=1), torch.device("cpu"))
    if missing_scale:
        with pytest.raises(ValueError, match=r"Missing ModelOpt .*transformer\.orig\.1\.weight_scale"):
            proxy_module.load_with_checkpoint_proxies(*args)
        assert model.transformer.blocks[1] not in processed
        return

    proxy_module.load_with_checkpoint_proxies(*args)

    assert isinstance(adapter_selection.spy_return, ModelOptFp8CheckpointAdapter)
    assert adapter_selection.call_count == 2
    assert all(call.args == (model, model.weights_sources[0], True) for call in adapter_selection.call_args_list)
    assert sorted(converted) == ["transformer.blocks.0.weight", "transformer.blocks.1.weight"]
    assert processed == set(model.transformer.blocks)
    for block in model.transformer.blocks:
        torch.testing.assert_close(block.weight, expected_blocks[block])


@pytest.mark.parametrize("checkpoint_key", ["block.to_q.weight", "unmapped.weight"])
def test_checkpoint_proxy_adapter_validates_names(mocker, checkpoint_key):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module

    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.block = nn.Module()
    model.transformer.block.to_qkv = nn.Linear(2, 2, bias=False)
    alias = "transformer.block.to_q.weight"
    model.remap_checkpoint_key = lambda name: None
    source = DiffusersPipelineLoader.ComponentSource("unused", "transformer", None, prefix="transformer.")
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model="unused"))
    loader.quant_config = ModelOptFp8Config("FP8", True, None, [])
    group = proxy_module._LoadGroup(
        "transformer.block",
        model.transformer.block,
        model.transformer,
        required_names={"transformer.block.to_qkv.weight"},
        checkpoint_entries={alias: (checkpoint_key, "unused.safetensors")},
        checkpoint_sources=[(source, [alias])],
    )
    tensor = torch.ones(2, 2)

    proxy = proxy_module._CheckpointProxy.__new__(proxy_module._CheckpointProxy)
    nn.Module.__init__(proxy)
    proxy.tensor_bindings = {alias: ("tensor_0", Path("unused"), checkpoint_key)}
    proxy.register_parameter("tensor_0", nn.Parameter(tensor, requires_grad=False))
    convert = mocker.Mock(side_effect=lambda name, tensor: tensor)

    if checkpoint_key == "unmapped.weight":
        with pytest.raises(ValueError, match="Cannot map adapted checkpoint tensor 'transformer.unmapped.weight'"):
            list(proxy_module._adapt_group_weights(loader, model, group, proxy, convert))
        convert.assert_not_called()
        return

    adapted = list(proxy_module._adapt_group_weights(loader, model, group, proxy, convert))

    assert len(adapted) == 1 and adapted[0][0] == "to_q.weight"
    torch.testing.assert_close(adapted[0][1], tensor)
    convert.assert_called_once()
    assert convert.call_args.args[0] == alias
    torch.testing.assert_close(convert.call_args.args[1], tensor)


def test_pre_sharded_groups_require_component_sources(mocker):
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    model = nn.Module()
    model.transformer = nn.Module()
    loader = _make_loader_with_weights([])
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )
    index = mocker.patch.object(proxy_module, "build_checkpoint_source_plan")

    with pytest.raises(ValueError, match="checkpoint sources are missing DiT prefixes"):
        proxy_module._plan_checkpoint_groups(loader, model, discovered)

    index.assert_not_called()


def test_pre_sharded_groups_apply_model_remap(tmp_path):
    from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _plan_checkpoint_groups
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.transformer._hsdp_shard_conditions = [lambda name, module: False]
            self.transformer._hsdp_pre_sharded_block_load = True

        @staticmethod
        def remap_checkpoint_key(name):
            return "transformer.weight" if name == "transformer.renamed" else name

    checkpoint = tmp_path / "model.safetensors"
    save_file({"renamed": torch.ones(2, 2)}, str(checkpoint))
    source = SimpleNamespace(
        model_or_path=str(tmp_path),
        subfolder=None,
        revision=None,
        prefix="transformer.",
    )
    model = Pipeline()
    model.weights_sources = [source]
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=str(tmp_path)))
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )
    groups, _ = _plan_checkpoint_groups(
        loader,
        model,
        discovered,
    )

    assert groups[0].checkpoint_entries["transformer.weight"] == ("renamed", str(checkpoint))


def test_pre_sharded_groups_require_block_load_opt_in(tmp_path):
    """A DiT whose block-local loading is unverified is rejected before any checkpoint read."""
    from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _plan_checkpoint_groups
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.blocks = nn.ModuleList([nn.Linear(2, 2, bias=False)])
    model.transformer._hsdp_shard_conditions = [lambda name, _: name == "blocks.0"]
    model.weights_sources = [
        SimpleNamespace(model_or_path=str(tmp_path), subfolder=None, revision=None, prefix="transformer.")
    ]
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=str(tmp_path)))
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )

    with pytest.raises(ValueError, match="_hsdp_pre_sharded_block_load"):
        _plan_checkpoint_groups(loader, model, discovered)


def test_cosmos3_transformers_opt_in_to_pre_sharded_block_load():
    from vllm_omni.diffusion.models.cosmos3 import Cosmos3EdgeVFMTransformer, Cosmos3VFMTransformer

    assert Cosmos3VFMTransformer._hsdp_pre_sharded_block_load is True
    assert Cosmos3EdgeVFMTransformer._hsdp_pre_sharded_block_load is True


def test_pre_sharded_groups_assign_nested_blocks_before_parent_and_root(tmp_path):
    from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _plan_checkpoint_groups
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    model = nn.Module()
    root = model.transformer = nn.Module()
    root.weight = nn.Parameter(torch.ones(2))
    root.block = nn.Module()
    root.block.weight = nn.Parameter(torch.ones(2))
    root.block.inner = nn.Linear(2, 2, bias=False)
    root._hsdp_shard_conditions = [lambda name, _: name in {"block", "block.inner"}]
    root._hsdp_pre_sharded_block_load = True
    checkpoint = tmp_path / "model.safetensors"
    save_file(root.state_dict(), str(checkpoint))
    model.weights_sources = [DiffusersPipelineLoader.ComponentSource(str(tmp_path), None, None, prefix="transformer.")]
    loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=str(tmp_path)))
    discovered = PipelineModules(dits=[root], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[])

    groups, planned = _plan_checkpoint_groups(loader, model, discovered)

    expected = [
        ("transformer.block.inner", root.block.inner),
        ("transformer.block", root.block),
        ("transformer", root),
    ]
    assert [group.name for group in groups] == [name for name, _ in expected]
    for group, (name, module) in zip(groups, expected):
        # Nested modules and their weights must belong to exactly one group.
        assert group.managed_modules == [module]
        model_name = f"{name}.weight"
        assert group.required_names == {model_name}
        assert group.checkpoint_entries == {model_name: (model_name.removeprefix("transformer."), str(checkpoint))}
    assert planned == frozenset(dict(model.named_parameters()))


def test_pre_sharded_proxies_reject_duplicate_checkpoint_destinations(tmp_path, mocker):
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig, HSDPShardContext
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module

    checkpoint = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(2)}, str(checkpoint))
    root = nn.Module()
    groups = [
        proxy_module._LoadGroup(
            name, nn.Module(), root, checkpoint_entries={f"{name}.weight": ("weight", str(checkpoint))}
        )
        for name in ("first", "second")
    ]
    mocker.patch.object(proxy_module, "prepare_hsdp_shard_context", return_value=HSDPShardContext({}))
    mocker.patch.object(proxy_module, "shard_hsdp_module")
    read = mocker.patch.object(proxy_module, "dcp_load")

    with pytest.raises(ValueError, match="multiple proxy destinations"):
        proxy_module._load_checkpoint_shards(groups, HSDPInferenceConfig(enabled=True), torch.device("cpu"), 1)
    read.assert_not_called()


def _read_planned_proxy(tmp_path, mocker, entries):
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig, HSDPShardContext
    from vllm_omni.diffusion.model_loader import checkpoint_load_proxy as proxy_module

    group = proxy_module._LoadGroup(
        "block",
        nn.Module(),
        nn.Module(),
        checkpoint_entries={f"block.{key}": (key, str(tmp_path / filename)) for key, filename in entries.items()},
    )
    mocker.patch.object(proxy_module, "prepare_hsdp_shard_context", return_value=HSDPShardContext({}))
    mocker.patch.object(proxy_module, "shard_hsdp_module")
    proxies, _ = proxy_module._load_checkpoint_shards(
        [group], HSDPInferenceConfig(enabled=True), torch.device("cpu"), 1
    )
    return dict(proxies["block"].weights([f"block.{key}" for key in entries]))


@pytest.mark.parametrize("planned", ["a.safetensors", "b.safetensors"])
def test_pre_sharded_proxies_read_the_planned_file(tmp_path, mocker, planned):
    # Same key, different values, same directory: the plan, not file order, picks the source.
    values = {"a.safetensors": [1.0, 2.0], "b.safetensors": [91.0, 92.0]}
    for filename, value in values.items():
        save_file({"weight": torch.tensor(value)}, str(tmp_path / filename))

    weights = _read_planned_proxy(tmp_path, mocker, {"weight": planned})

    torch.testing.assert_close(weights["block.weight"], torch.tensor(values[planned]), rtol=0, atol=0)


@pytest.mark.parametrize("planned", ["a.safetensors", "b.safetensors"])
def test_pre_sharded_proxies_reject_a_key_duplicated_in_planned_files(tmp_path, mocker, planned):
    # Both files are planned (for different keys) and both store weight.
    save_file({"weight": torch.ones(2), "a_only": torch.ones(2)}, str(tmp_path / "a.safetensors"))
    save_file({"weight": torch.zeros(2), "b_only": torch.ones(2)}, str(tmp_path / "b.safetensors"))
    entries = {"weight": planned, "a_only": "a.safetensors", "b_only": "b.safetensors"}

    with pytest.raises(ValueError, match="must be stored once"):
        _read_planned_proxy(tmp_path, mocker, entries)


def _write_index_with_packed_sidecar(directory: Path) -> None:
    """A BF16 index plus an unindexed packed file in the same directory (FastH3 QAD layout)."""
    shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
    save_file({"transformer_blocks.0.norm1.weight": torch.ones(2)}, str(directory / shard))
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"transformer_blocks.0.norm1.weight": shard}})
    )
    save_file(
        {
            "transformer_blocks.0.attn.to_q::_nvfp4_weight": torch.zeros(2, 1, dtype=torch.uint8),
            "transformer_blocks.0.attn.to_q::_nvfp4_alpha": torch.tensor(2.0),
        },
        str(directory / "nvfp4_weights.safetensors"),
    )


@pytest.mark.parametrize("sidecar_file", ["nvfp4_weights.safetensors", "missing.safetensors"], ids=["found", "missing"])
def test_pre_sharded_groups_plan_packed_sidecar_next_to_index(tmp_path: Path, sidecar_file: str) -> None:
    from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _plan_checkpoint_groups
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    checkpoint = tmp_path / "transformer"
    checkpoint.mkdir()
    _write_index_with_packed_sidecar(checkpoint)

    class Pipeline(nn.Module):
        @staticmethod
        def _remap_ckpt_key(name):
            return name.replace("transformer.transformer_blocks.", "transformer.blocks.")

    model = Pipeline()
    model.transformer = nn.Module()
    model.transformer.blocks = nn.ModuleList([nn.Module()])
    model.transformer.blocks[0].norm1 = nn.Module()
    model.transformer.blocks[0].norm1.weight = nn.Parameter(torch.empty(2))
    model.transformer._hsdp_shard_conditions = [lambda name, module: name == "blocks.0"]
    model.transformer._hsdp_pre_sharded_block_load = True
    packed = DiffusersPipelineLoader.ComponentSource(
        str(tmp_path),
        "transformer",
        None,
        prefix="transformer.",
        allow_patterns_overrides=[sidecar_file],
    )
    model.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(str(tmp_path), "transformer", None, prefix="transformer."),
        packed,
    ]
    loader = _make_loader_with_weights([])
    loader.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    discovered = PipelineModules(
        dits=[model.transformer], dit_names=["transformer"], encoders=[], encoder_names=[], vaes=[]
    )

    if sidecar_file == "missing.safetensors":
        with pytest.raises(ValueError, match="No compatible safetensors entries for pre_sharded source"):
            _plan_checkpoint_groups(loader, model, discovered)
        return

    groups, _ = _plan_checkpoint_groups(loader, model, discovered)

    block = next(group for group in groups if group.name == "transformer.blocks.0")
    assert {key: Path(path).name for key, path in block.checkpoint_entries.values()} == {
        "transformer_blocks.0.norm1.weight": "diffusion_pytorch_model-00001-of-00001.safetensors",
        "transformer_blocks.0.attn.to_q::_nvfp4_weight": "nvfp4_weights.safetensors",
        "transformer_blocks.0.attn.to_q::_nvfp4_alpha": "nvfp4_weights.safetensors",
    }
    # The packed tensors stay attached to their own source, so adapters and
    # quantization config are resolved for the sidecar, not the BF16 index.
    by_source = {id(source): names for source, names in block.checkpoint_sources}
    assert sorted(by_source[id(packed)]) == [
        "transformer.blocks.0.attn.to_q::_nvfp4_alpha",
        "transformer.blocks.0.attn.to_q::_nvfp4_weight",
    ]


def test_pinned_dit_keeps_the_ordinary_loader():
    """A PINNED DiT must not enter the checkpoint-mmap plan."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.model_loader.diffusers_loader import _dit_modules_for_mmap_plan

    modules = SimpleNamespace(
        dit_names=["transformer", "transformer_2"],
        dits=[nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)],
    )
    plan = OffloadPlan(component_backing={"transformer": BackingKind.PINNED})
    assert [name for name, _ in _dit_modules_for_mmap_plan(modules, plan)] == ["transformer_2"]
    assert len(_dit_modules_for_mmap_plan(modules, None)) == 2


def test_unselected_dit_keeps_the_ordinary_loader():
    """A DiT the run did not select must not enter the checkpoint-mmap plan.

    The backend only realizes selected components, so planning an unselected
    DiT would skip its ordinary weight source and leave random weights on the
    device it is subsequently placed on.
    """
    from types import SimpleNamespace

    from vllm_omni.diffusion.model_loader.diffusers_loader import _dit_modules_for_mmap_plan

    modules = SimpleNamespace(
        dit_names=["transformer"],
        dits=[nn.Linear(2, 2, bias=False)],
    )
    assert _dit_modules_for_mmap_plan(modules, None) == (("transformer", modules.dits[0]),)
    assert _dit_modules_for_mmap_plan(modules, None, selected=False) == ()


def _encoder_mmap_plan(backing: BackingKind) -> OffloadPlan:
    return OffloadPlan(
        encoder_component_types={"text_encoder": "text_encoder"},
        one_shot_component_paths=frozenset({"text_encoder"}),
        component_backing={"text_encoder": backing},
    )


def _encoder_modules(encoder: nn.Module) -> PipelineModules:
    return PipelineModules(
        dits=[],
        dit_names=[],
        encoders=[encoder],
        encoder_names=["text_encoder"],
        vaes=[],
    )


class _SplitQKVEncoder(nn.Module):
    """An encoder whose checkpoint keeps Q, K and V as separate tensors."""

    def __init__(self, *, is_loaded: bool = True, out_features: int = 2):
        super().__init__()
        # A USP rank that owns no encoder shard builds a stub with this False.
        self.is_loaded = is_loaded
        self.q = nn.Linear(2, out_features, bias=False)
        self.k = nn.Linear(2, out_features, bias=False)
        self.v = nn.Linear(2, out_features, bias=False)

    @staticmethod
    def map_checkpoint_weight_name(name, *args, **kwargs):
        return name, None


@pytest.mark.parametrize(
    ("backing", "sequence_parallel_size", "planned", "requested", "loaded"),
    [
        (
            BackingKind.DISK,
            1,
            frozenset({"transformer."}),
            ["text_encoder."],
            ["text_encoder.k.weight", "text_encoder.q.weight", "text_encoder.v.weight"],
        ),
        (BackingKind.CHECKPOINT_MMAP, 1, frozenset({"transformer.", "text_encoder."}), [], []),
        # With DP=1 and SP>1 the DiT AllGathers over the sequence-parallel
        # group, so the backend releases the mmap handles after loading. An
        # encoder planned in that topology would never be realized; it must
        # keep the ordinary loader even though its own transfer is rank-local.
        (
            BackingKind.CHECKPOINT_MMAP,
            2,
            frozenset({"transformer."}),
            ["text_encoder."],
            ["text_encoder.k.weight", "text_encoder.q.weight", "text_encoder.v.weight"],
        ),
    ],
)
def test_one_shot_encoder_joins_the_mmap_plan_only_with_a_served_backing(
    monkeypatch, tmp_path: Path, backing, sequence_parallel_size, planned, requested, loaded
):
    """A one-shot DISK encoder with split Q/K/V keeps its ordinary weight source.

    Only CHECKPOINT_MMAP is realized from the plan, so the DISK case must not
    skip ordinary loading. The mmap case is the control that proves the
    encoder is otherwise eligible to be planned.
    """
    import vllm_omni.diffusion.model_loader.host_weight_plan as plan_mod

    monkeypatch.setattr(plan_mod, "get_direct_mmap_adapter", lambda _model: None)

    def checkpoint(directory: str, tensors: dict[str, torch.Tensor]) -> Path:
        root = tmp_path / directory
        root.mkdir()
        save_file(tensors, str(root / "model.safetensors"))
        return root

    dit_root = checkpoint("transformer", {"weight": torch.ones(2, 2)})
    encoder_root = checkpoint(
        "text_encoder",
        {
            f"{name}.weight": torch.arange(4, dtype=torch.float32).view(2, 2) + offset
            for offset, name in enumerate(("q", "k", "v"))
        },
    )

    class Pipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []
        _offload_plan = _encoder_mmap_plan(backing)

        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.text_encoder = _SplitQKVEncoder()
            self.weights_sources = (
                DiffusersPipelineLoader.ComponentSource(str(dit_root), None, None, prefix="transformer."),
                DiffusersPipelineLoader.ComponentSource(str(encoder_root), None, None, prefix="text_encoder."),
            )
            self.loaded_weight_names: list[str] = []

        def load_weights(self, weights):
            self.loaded_weight_names = [name for name, _ in weights]
            return set(self.loaded_weight_names)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            sequence_parallel_size=sequence_parallel_size,
            use_hsdp=False,
            tensor_parallel_size=1,
        ),
        quantization_config=None,
        diffusion_attention_schedule=None,
        # Select the encoder for offload as well. The AllGather transfer keeps
        # the DiT on the distributed backend; with one rank it is a no-op.
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = Pipeline()
    requested_prefixes: list[str] = []

    def get_weights(source, model=None):
        requested_prefixes.append(source.prefix)
        with safe_open(Path(source.model_or_path) / "model.safetensors", framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield source.prefix + key, handle.get_tensor(key)

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader._get_weights_iterator = get_weights  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]

    assert loader.load_model(load_device="cpu") is model
    plan = loader.take_host_weight_plan()
    assert plan is not None
    assert plan.planned_source_prefixes == planned
    assert requested_prefixes == requested
    assert sorted(model.loaded_weight_names) == loaded


def test_encoder_stub_rank_is_excluded_and_keeps_the_dit_mmap_plan(tmp_path: Path, monkeypatch):
    """A rank that owns no encoder shard must not invalidate the DiT plan."""
    import vllm_omni.diffusion.model_loader.host_weight_plan as plan_mod

    monkeypatch.setattr(plan_mod, "get_direct_mmap_adapter", lambda _model: None)
    (tmp_path / "transformer").mkdir()
    save_file({"weight": torch.ones(2, 2)}, str(tmp_path / "transformer" / "model.safetensors"))
    dit_source = SimpleNamespace(
        model_or_path=str(tmp_path / "transformer"), subfolder=None, revision=None, prefix="transformer."
    )

    class Pipeline(nn.Module):
        def __init__(self, is_loaded: bool):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.text_encoder = _SplitQKVEncoder(is_loaded=is_loaded)

    def mmap_plan(is_loaded: bool):
        model = Pipeline(is_loaded)
        # A stub rank has no encoder weight source at all.
        encoders = () if not is_loaded else (("text_encoder", model.text_encoder),)
        return model, build_checkpoint_mmap_plan(
            model,
            dit_modules=(("transformer", model.transformer),),
            sources=(dit_source,),
            model_path=None,
            tensor_parallel_size=1,
            use_hsdp=False,
            online_quantization=False,
            encoder_modules=encoders,
        )

    def select(is_loaded: bool):
        return DiffusersPipelineLoader._mmap_encoder_modules(
            _encoder_modules(mmap_plan(is_loaded)[0].text_encoder),
            _encoder_mmap_plan(BackingKind.CHECKPOINT_MMAP),
            selected=True,
            use_hsdp=False,
            dp_size=2,
            uses_allgather=False,
        )

    stub_model, stub_result = mmap_plan(is_loaded=False)
    assert select(is_loaded=False) == ()
    assert stub_result.plan is not None
    assert stub_result.plan.planned_source_prefixes == frozenset({"transformer."})
    assert set(stub_result.plan.bindings) == {"transformer.weight"}

    _, loaded_result = mmap_plan(is_loaded=True)
    assert [name for name, _encoder in select(is_loaded=True)] == ["text_encoder"]
    # An encoder that is planned without a weight source is dropped from the
    # plan instead of taking the DiT with it.
    assert loaded_result.plan is not None
    assert loaded_result.plan.planned_source_prefixes == frozenset({"transformer."})


def test_encoder_incompatible_with_the_plan_keeps_the_dit_mmap_plan(tmp_path: Path, monkeypatch):
    """An encoder failure must not send the DiT back to ordinary loading."""
    import vllm_omni.diffusion.model_loader.host_weight_plan as plan_mod

    monkeypatch.setattr(plan_mod, "get_direct_mmap_adapter", lambda _model: None)
    full = torch.arange(4, dtype=torch.float32).view(2, 2)
    (tmp_path / "transformer").mkdir()
    save_file({"weight": full}, str(tmp_path / "transformer" / "model.safetensors"))
    (tmp_path / "text_encoder").mkdir()
    save_file(
        {f"{name}.weight": full + offset for offset, name in enumerate(("q", "k", "v"))},
        str(tmp_path / "text_encoder" / "model.safetensors"),
    )
    sources = tuple(
        SimpleNamespace(model_or_path=str(tmp_path / name), subfolder=None, revision=None, prefix=f"{name}.")
        for name in ("transformer", "text_encoder")
    )

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            # TP=2 keeps half of every encoder output feature at runtime.
            self.text_encoder = _SplitQKVEncoder(out_features=1)

    model = Pipeline()
    result = build_checkpoint_mmap_plan(
        model,
        dit_modules=(("transformer", model.transformer),),
        sources=sources,
        model_path=None,
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
        encoder_modules=(("text_encoder", model.text_encoder),),
    )

    assert result.plan is not None
    assert result.plan.planned_source_prefixes == frozenset({"transformer."})
    assert set(result.plan.bindings) == {"transformer.weight"}
    assert result.fallback_reason is not None
    assert "text encoder" in result.fallback_reason
    assert "text_encoder" in result.fallback_reason

    # The DiT alone must still be validated; a broken DiT keeps the fallback.
    save_file({"other": full}, str(tmp_path / "transformer" / "model.safetensors"))
    failed = build_checkpoint_mmap_plan(
        model,
        dit_modules=(("transformer", model.transformer),),
        sources=sources,
        model_path=None,
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
        encoder_modules=(("text_encoder", model.text_encoder),),
    )
    assert failed.plan is None
    assert failed.fallback_reason is not None


@pytest.mark.parametrize(
    ("keys", "source_shapes", "target_rows", "expected_shapes"),
    [
        (
            ("q_proj.weight", "k_proj.weight", "v_proj.weight"),
            ((3, 2), (3, 2), (2, 2)),
            8,
            ((4, 2), (2, 2), (2, 2)),
        ),
        (
            ("gate_proj.weight", "up_proj.weight"),
            ((3, 2), (1, 2)),
            4,
            ((2, 2), (2, 2)),
        ),
    ],
)
def test_fused_source_shapes_must_match_each_projection(tmp_path, keys, source_shapes, target_rows, expected_shapes):
    """A fusion that concatenates to the right total can still misalign rows."""
    from safetensors.torch import save_file

    from vllm_omni.diffusion.model_loader.host_weight_plan import (
        FusedTensorBinding,
        _validate_source_metadata,
    )

    path = tmp_path / "fused.safetensors"
    save_file(
        {key: torch.zeros(shape) for key, shape in zip(keys, source_shapes, strict=True)},
        str(path),
    )
    target = torch.empty(target_rows, 2, device="meta")
    binding = FusedTensorBinding(
        checkpoint_keys=keys,
        file_paths=(str(path),) * len(keys),
        fuse=torch.cat,
        expected_shapes=expected_shapes,
    )
    with pytest.raises(RuntimeError, match="shape mismatch for fused source"):
        _validate_source_metadata({"encoder.proj.weight": target}, {"encoder.proj.weight": binding})

    corrected = tmp_path / "corrected.safetensors"
    save_file(
        {key: torch.zeros(shape) for key, shape in zip(keys, expected_shapes, strict=True)},
        str(corrected),
    )
    aligned = FusedTensorBinding(
        checkpoint_keys=keys,
        file_paths=(str(corrected),) * len(keys),
        fuse=torch.cat,
        expected_shapes=expected_shapes,
    )
    _validate_source_metadata({"encoder.proj.weight": target}, {"encoder.proj.weight": aligned})


@pytest.mark.parametrize(
    ("data_parallel_size", "sequence_parallel_size", "uses_allgather", "expected"),
    [
        (1, 1, True, 1),
        (1, 4, True, 4),
        (4, 2, True, 4),
        (1, 4, False, 1),
    ],
)
def test_encoder_transport_group_size_matches_the_backend(
    data_parallel_size, sequence_parallel_size, uses_allgather, expected
):
    from vllm_omni.diffusion.model_loader.diffusers_loader import _encoder_transport_group_size

    assert (
        _encoder_transport_group_size(
            data_parallel_size=data_parallel_size,
            sequence_parallel_size=sequence_parallel_size,
            uses_allgather=uses_allgather,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("uses_allgather", "group_size", "expected"),
    [
        (True, 2, "AllGather"),
        (True, 4, "AllGather"),
        (True, 1, "rank-local"),
        (False, 4, "rank-local"),
    ],
)
def test_host_weight_plan_transfer_matches_the_source_group(uses_allgather, group_size, expected):
    """The plan log must use the same group as the source handling under SP."""
    from vllm_omni.diffusion.model_loader.diffusers_loader import _host_weight_plan_transfer

    assert _host_weight_plan_transfer(uses_allgather, group_size) == expected


def test_dlo_plan_failure_on_a_meta_model_fails_loudly(monkeypatch):
    """Do not hand a meta-built component to the ordinary loader.

    A pipeline that built its components for mmap streaming (for example the
    file-backed switch) leaves them on ``meta``. If the plan preflight rejects
    the checkpoint, ordinary weight loaders copy into those meta tensors and
    fail deep in loading; surface the planning reason instead.
    """
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = OmniDiffusionConfig(
        model="",
        dtype=torch.float32,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, sequence_parallel_size=1),
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=True,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.transformer.weight = nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)
    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    monkeypatch.setattr(
        loader_mod,
        "build_checkpoint_mmap_plan",
        lambda *_args, **_kwargs: HostWeightPlanResult(None, "checkpoint shape mismatch"),
    )
    loader.load_weights = lambda *_args, **_kwargs: pytest.fail(  # type: ignore[method-assign]
        "ordinary loading must not run for a model built on meta"
    )

    with pytest.raises(RuntimeError, match="checkpoint shape mismatch"):
        loader.load_model(load_device="cpu", device=torch.device("cpu"))


def test_meta_component_outside_a_partial_plan_is_rejected():
    """An encoder preflight can drop one component while the DiT plan survives."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.model_loader.diffusers_loader import _meta_components_outside_plan

    transformer = nn.Linear(2, 2, bias=False)
    transformer.weight = nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)
    encoder = nn.Linear(2, 2, bias=False)
    encoder.weight = nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)
    plan = SimpleNamespace(planned_source_prefixes=frozenset({"transformer."}))
    assert _meta_components_outside_plan(plan, (("transformer", transformer), ("encoder", encoder))) == ["encoder"]
    encoder.weight = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    assert _meta_components_outside_plan(plan, (("transformer", transformer), ("encoder", encoder))) == []


def test_online_quantized_encoder_keeps_the_dit_mmap_plan(monkeypatch, tmp_path: Path):
    """An online FP8 encoder must not take the plan, or the DiT, down with it."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    class Pipeline(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []
        _offload_plan = _encoder_mmap_plan(BackingKind.CHECKPOINT_MMAP)

        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.text_encoder = _SplitQKVEncoder()
            self.text_encoder.q.quant_method = SimpleNamespace(uses_meta_device=True)
            self.weights_sources = (
                DiffusersPipelineLoader.ComponentSource(
                    str(tmp_path / "transformer"), None, None, prefix="transformer."
                ),
                DiffusersPipelineLoader.ComponentSource(
                    str(tmp_path / "text_encoder"), None, None, prefix="text_encoder."
                ),
            )

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config="fp8",
        diffusion_attention_schedule=None,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    model = Pipeline()
    planned_encoders: list[tuple[str, nn.Module]] = []
    loaded_sources: list[str] = []

    def fake_plan(_model, *, encoder_modules, **_kwargs):
        planned_encoders.extend(encoder_modules)
        return HostWeightPlanResult(
            HostWeightPlan(
                backing_kind="checkpoint_mmap",
                bindings={},
                planned_source_prefixes=frozenset({"transformer."}),
            )
        )

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model, sources=(), **_: loaded_sources.extend(  # type: ignore[method-assign]
        source.prefix for source in sources
    )
    finalized_scopes: list[frozenset[str]] = []
    loader._process_weights_after_loading = lambda _model, _device, **kwargs: finalized_scopes.append(  # type: ignore[method-assign]
        kwargs.get("only_modules", frozenset())
    )
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(loader_mod, "build_checkpoint_mmap_plan", fake_plan)

    assert loader.load_model(load_device="cpu") is model
    assert planned_encoders == []
    assert loaded_sources == ["text_encoder."]
    assert finalized_scopes == [frozenset({"text_encoder"})]
    plan = loader.take_host_weight_plan()
    assert plan is not None and plan.planned_source_prefixes == frozenset({"transformer."})


@pytest.mark.parametrize("uses_meta_device", [True, False])
@pytest.mark.parametrize("post_load_device", [False, True])
def test_quantized_dit_outside_the_plan_finalizes(
    monkeypatch, tmp_path: Path, uses_meta_device: bool, post_load_device: bool
):
    """The reverse mix: only the encoder streams, the quantized DiT must finalize."""
    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(
            data_parallel_size=1, sequence_parallel_size=1, use_hsdp=False, tensor_parallel_size=1
        ),
        quantization_config=(
            SimpleNamespace(is_checkpoint_quantized=True, is_checkpoint_fp8_serialized=True)
            if post_load_device
            else None
        ),
        diffusion_attention_schedule=None,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    class QuantizedDitModel(nn.Module):
        _dit_modules: ClassVar[list[str]] = ["transformer"]
        _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
        _vae_modules: ClassVar[list[str]] = []
        _resident_modules: ClassVar[list[str]] = []
        _offload_plan = _encoder_mmap_plan(BackingKind.CHECKPOINT_MMAP)

        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.transformer.quant_method = SimpleNamespace(uses_meta_device=uses_meta_device)
            self.text_encoder = nn.Linear(2, 2, bias=False)
            self.weights_sources = (
                DiffusersPipelineLoader.ComponentSource(
                    str(tmp_path / "transformer"), None, None, prefix="transformer."
                ),
                DiffusersPipelineLoader.ComponentSource(
                    str(tmp_path / "text_encoder"), None, None, prefix="text_encoder."
                ),
            )

    model = QuantizedDitModel()
    loaded_sources: list[str] = []
    planned_encoders: list[tuple[str, nn.Module]] = []

    def fake_plan(_model, *, encoder_modules, **_kwargs):
        planned_encoders.extend(encoder_modules)
        return HostWeightPlanResult(
            HostWeightPlan(
                backing_kind="checkpoint_mmap",
                bindings={},
                planned_source_prefixes=frozenset({"text_encoder."}),
            )
        )

    loader._init_from_load_format = lambda *_args, **_kwargs: model  # type: ignore[method-assign]
    loader.load_weights = lambda _model, sources=(), **_: loaded_sources.extend(  # type: ignore[method-assign]
        source.prefix for source in sources
    )
    finalized: list[tuple[frozenset[str], torch.device]] = []
    loader._process_weights_after_loading = lambda _model, device, **kwargs: finalized.append(  # type: ignore[method-assign]
        (kwargs.get("only_modules", frozenset()), device)
    )
    loader._apply_skip_softmax_calibration = lambda _model: None  # type: ignore[method-assign]
    monkeypatch.setattr(loader_mod, "build_checkpoint_mmap_plan", fake_plan)

    device = torch.device("cuda") if post_load_device else None
    assert loader.load_model(load_device="cpu", device=device) is model
    assert [name for name, _ in planned_encoders] == ["text_encoder"]
    assert loaded_sources == ["transformer."]
    assert finalized == [(frozenset({"transformer"}), device if post_load_device else torch.device("cpu"))]
    plan = loader.take_host_weight_plan()
    assert plan is not None and plan.planned_source_prefixes == frozenset({"text_encoder."})


def test_broadcast_model_weights_only_prefixes_filters_tensors(mocker):
    """Ensure only_prefixes broadcasts matching tensors and leaves other components untouched."""
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=1)
    mocker.patch("torch.distributed.get_backend", return_value="gloo")
    mocker.patch("torch.distributed.barrier")
    mocker.patch("torch.distributed.broadcast", side_effect=lambda tensor, src: tensor.fill_(9.0))

    model = nn.Module()
    model.transformer = nn.Linear(2, 2, bias=False)
    model.text_encoder = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.transformer.weight.zero_()
        model.text_encoder.weight.fill_(2.5)

    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(use_hsdp=False),
        enable_broadcast_weight_load=True,
        quantization_config=None,
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    loader._broadcast_model_weights(
        model,
        target_device=torch.device("cpu"),
        src_rank=0,
        only_prefixes=("transformer.",),
    )

    assert torch.allclose(model.transformer.weight, torch.full((2, 2), 9.0))
    assert torch.allclose(model.text_encoder.weight, torch.full((2, 2), 2.5))


@pytest.mark.parametrize(
    "case,parallel_overrides,load_format,lora_application,expected_msg",
    [
        (
            "tp",
            {"tensor_parallel_size": 2},
            "default",
            "runtime",
            "weights are sharded across ranks",
        ),
        (
            "pp",
            {"pipeline_parallel_size": 2},
            "default",
            "runtime",
            "weights are sharded across ranks",
        ),
        (
            "ep",
            {"enable_expert_parallel": True},
            "default",
            "runtime",
            "weights are sharded across ranks",
        ),
        (
            "diffusers_format",
            {},
            "diffusers",
            "runtime",
            "load_format='default'",
        ),
        (
            "startup_merge",
            {},
            "default",
            "startup-merge",
            "startup-merge",
        ),
    ],
)
def test_non_hsdp_broadcast_weight_load_falls_back_with_warning(
    mocker,
    caplog,
    case: str,
    parallel_overrides: dict,
    load_format: str,
    lora_application: str,
    expected_msg: str,
):
    """Unsupported non-HSDP configurations must fall back to per-rank loading and emit a warning."""
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=2)
    mocker.patch("torch.distributed.get_rank", return_value=1)

    parallel_kwargs = {
        "use_hsdp": False,
        "data_parallel_size": 1,
        "sequence_parallel_size": 2,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "text_encoder_tp_size": 1,
        "enable_expert_parallel": False,
    }
    parallel_kwargs.update(parallel_overrides)
    od_config = _loader_config(
        dtype=torch.float32,
        parallel_config=SimpleNamespace(**parallel_kwargs),
        enable_broadcast_weight_load=True,
        lora_application=lora_application,
        quantization_config=None,
        diffusion_attention_schedule=None,
        model="unused",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Linear(2, 2, bias=False)
            self.diffusers_loaded = False

        def load_weights(self):
            self.diffusers_loaded = True

    model = _DummyModel()
    load_calls: list[str] = []
    loader._init_from_load_format = mocker.Mock(return_value=model)  # type: ignore[method-assign]
    loader.load_weights = mocker.Mock(side_effect=lambda *_a, **_kw: load_calls.append("load"))  # type: ignore[method-assign]
    loader._broadcast_model_weights = mocker.Mock()  # type: ignore[method-assign]
    loader._process_weights_after_loading = mocker.Mock()  # type: ignore[method-assign]
    loader._apply_skip_softmax_calibration = mocker.Mock()  # type: ignore[method-assign]

    with caplog.at_level("WARNING"):
        loader.load_model(load_device="cpu", load_format=load_format)

    loader._broadcast_model_weights.assert_not_called()
    if load_format == "diffusers":
        assert model.diffusers_loaded is True
    else:
        assert load_calls == ["load"]
    assert expected_msg in caplog.text, f"[{case}] expected {expected_msg!r} in warning logs: {caplog.text!r}"


def _mp_worker_non_hsdp_broadcast_replicated(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _ReplicatedPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4, bias=False)
                self.transformer.register_buffer("scale_buf", torch.zeros(3))
                self.vae = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.transformer.weight.zero_()
                    self.vae.weight.zero_()
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )
                self.post_load_calls = 0

            def post_load_weights(self):
                self.post_load_calls += 1

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _ReplicatedPipeline()
        load_calls: list[int] = []

        def fake_load_weights(_model, **_kwargs):
            load_calls.append(rank)
            with torch.no_grad():
                _model.transformer.weight.fill_(3.25)
                _model.transformer.scale_buf.fill_(7.0)
                _model.vae.weight.fill_(1.5)
            _model.post_load_weights()

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 3.25))
        assert torch.allclose(model.transformer.scale_buf, torch.full((3,), 7.0))
        assert torch.allclose(model.vae.weight, torch.full((2, 2), 1.5))
        assert model.transformer.weight.device.type == "cpu"
        assert model.post_load_calls == 1
        assert load_calls == ([0] if rank == 0 else [])

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_weight_load_replicated_multiprocess(tmp_path):
    """Non-HSDP replicated SP/CFG/DP models load on rank 0 only and broadcast to peers."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_replicated,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_reversed_order(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _ReversedOrderPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                transformer = nn.Linear(2, 2, bias=False)
                transformer.register_buffer("scale_buf", torch.zeros(3))
                vae = nn.Linear(2, 2, bias=False)
                vae.register_buffer("scale_buf", torch.zeros(3))
                with torch.no_grad():
                    transformer.weight.zero_()
                    vae.weight.zero_()
                if rank == 1:
                    self.vae = vae
                    self.transformer = transformer
                else:
                    self.transformer = transformer
                    self.vae = vae
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _ReversedOrderPipeline()
        load_calls: list[int] = []

        def fake_load_weights(_model, **_kwargs):
            load_calls.append(rank)
            with torch.no_grad():
                _model.transformer.weight.fill_(3.25)
                _model.transformer.scale_buf.fill_(7.0)
                _model.vae.weight.fill_(1.5)
                _model.vae.scale_buf.fill_(8.0)

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert torch.allclose(model.transformer.weight, torch.full((2, 2), 3.25))
        assert torch.allclose(model.transformer.scale_buf, torch.full((3,), 7.0))
        assert torch.allclose(model.vae.weight, torch.full((2, 2), 1.5))
        assert torch.allclose(model.vae.scale_buf, torch.full((3,), 8.0))
        assert load_calls == ([0] if rank == 0 else [])

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_weight_load_reversed_registration_order_multiprocess(tmp_path):
    """Canonical name-sorted packing keeps weights aligned even when module registration order differs across ranks."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_reversed_order,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_mixed_te_tp(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _MixedTpPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
            _vae_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4, bias=False)
                self.text_encoder = nn.Linear(4, 2, bias=False)
                self.pre_sharded_encoder = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.transformer.weight.zero_()
                    self.text_encoder.weight.zero_()
                    self.pre_sharded_encoder.weight.fill_(100.0 * (rank + 1))
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "text_encoder"), None, None, prefix="text_encoder."
                    ),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=world_size,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _MixedTpPipeline()
        loaded_prefixes: list[str] = []

        def fake_load_weights(_model, *, sources=None, planned_weights=(), **_kwargs):
            active = _model.weights_sources if sources is None else sources
            for src in active:
                loaded_prefixes.append(src.prefix)
                with torch.no_grad():
                    if src.prefix == "transformer.":
                        _model.transformer.weight.fill_(5.5)
                    elif src.prefix == "text_encoder.":
                        _model.text_encoder.weight.fill_(10.0 * (rank + 1))
            if rank != 0:
                assert "transformer.weight" in set(planned_weights)

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 5.5))
        assert torch.allclose(model.text_encoder.weight, torch.full((2, 4), 10.0 * (rank + 1)))
        assert torch.allclose(model.pre_sharded_encoder.weight, torch.full((2, 2), 100.0 * (rank + 1)))
        if rank == 0:
            assert loaded_prefixes == ["transformer.", "text_encoder."]
        else:
            assert loaded_prefixes == ["text_encoder."]

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_weight_load_mixed_text_encoder_tp_multiprocess(tmp_path):
    """Under USP + text_encoder_tp_size > 1, broadcast replicated DiT and keep per-rank encoder TP shards."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_mixed_te_tp,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_asymmetric(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _AsymmetricPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _encoder_modules: ClassVar[list[str]] = ["text_encoder"] if rank == 0 else []
            _vae_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    self.transformer.weight.zero_()
                sources = [
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                ]
                if rank == 0:
                    self.text_encoder = nn.Linear(3, 3, bias=False)
                    with torch.no_grad():
                        self.text_encoder.weight.zero_()
                    sources.append(
                        DiffusersPipelineLoader.ComponentSource(
                            os.path.join(temp_dir, "text_encoder"), None, None, prefix="text_encoder."
                        )
                    )
                self.weights_sources = tuple(sources)
                self.post_load_calls = 0

            def post_load_weights(self):
                self.post_load_calls += 1

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _AsymmetricPipeline()
        load_calls: list[int] = []

        def fake_load_weights(_model, **_kwargs):
            load_calls.append(rank)
            with torch.no_grad():
                _model.transformer.weight.fill_(6.25)
                if hasattr(_model, "text_encoder"):
                    _model.text_encoder.weight.fill_(2.75)
            _model.post_load_weights()

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 6.25))
        if rank == 0:
            assert torch.allclose(model.text_encoder.weight, torch.full((3, 3), 2.75))
            assert load_calls == [0]
        else:
            assert load_calls == []
        assert model.post_load_calls == 1

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_weight_load_asymmetric_encoder_multiprocess(tmp_path):
    """When only rank 0 owns text_encoder (MiniMax-H3-Image pattern), broadcast DiT without deadlock."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_asymmetric,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_dlo_plan(rank: int, world_size: int, rendezvous: str, temp_dir: str) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _DloPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4, bias=False, device="meta")
                self.vae = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.vae.weight.zero_()
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            enable_distributed_layerwise_offload=True,
            dlo_use_allgather=False,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _DloPipeline()
        load_calls: list[list[str]] = []

        def fake_plan(*_args, **_kwargs):
            return HostWeightPlanResult(
                HostWeightPlan(
                    backing_kind="checkpoint_mmap",
                    bindings={"transformer.weight": SimpleNamespace(file_path=os.path.join(temp_dir, "t.safetensors"))},
                    planned_source_prefixes=frozenset({"transformer."}),
                )
            )

        def fake_load_weights(_model, *, sources=(), **_kwargs):
            load_calls.append([s.prefix for s in sources])
            with torch.no_grad():
                _model.vae.weight.fill_(4.5)

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        with patch.object(loader_mod, "build_checkpoint_mmap_plan", fake_plan):
            loader.load_model(load_device="cpu", device=torch.device("cpu"))

        plan = loader.take_host_weight_plan()
        assert plan is not None and plan.planned_source_prefixes == frozenset({"transformer."})
        assert model.transformer.weight.device.type == "meta"
        assert torch.allclose(model.vae.weight, torch.full((2, 2), 4.5))
        assert load_calls == ([["vae."]] if rank == 0 else [])

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_weight_load_with_dlo_host_weight_plan_multiprocess(tmp_path):
    """When DLO checkpoint-mmap owns meta DiT tensors, broadcast replicated ordinary sources safely."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_dlo_plan,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_asymmetric_online_quant(
    rank: int, world_size: int, rendezvous: str, temp_dir: str
) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _AsymmetricOnlineQuantPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _encoder_modules: ClassVar[list[str]] = ["text_encoder"] if rank == 0 else []
            _vae_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    self.transformer.weight.zero_()
                sources = [
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    )
                ]
                if rank == 0:
                    self.text_encoder = nn.Linear(2, 2, bias=False)
                    self.text_encoder.quant_method = SimpleNamespace(uses_meta_device=True)
                    sources.append(
                        DiffusersPipelineLoader.ComponentSource(
                            os.path.join(temp_dir, "text_encoder"), None, None, prefix="text_encoder."
                        )
                    )
                self.weights_sources = tuple(sources)

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _AsymmetricOnlineQuantPipeline()
        load_calls: list[int] = []

        def fake_load_weights(_model, **_kwargs):
            load_calls.append(rank)
            with torch.no_grad():
                _model.transformer.weight.fill_(2.0)

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert load_calls == [rank]
        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 2.0))
        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_asymmetric_online_quant_no_deadlock_multiprocess(tmp_path):
    """Rank-asymmetric online quantization must agree via all-gather without deadlocking peers."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_asymmetric_online_quant,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_ulysses_moe_shards(
    rank: int, world_size: int, rendezvous: str, temp_dir: str
) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _ShardedMoEBlock(nn.Module):
            _EP_SHARDED_SUFFIXES: ClassVar[tuple[str, ...]] = ("weight",)

            def __init__(self):
                super().__init__()
                self.ep_group = SimpleNamespace(world_size=world_size)
                self.weight = nn.Parameter(torch.zeros(4, 4))
                self.sinks = nn.Parameter(torch.zeros(2, 2))
                self.sinks.checkpoint_weight_transform = lambda t: t

        class _Magi2LikePipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = _ShardedMoEBlock()
                self.vae = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.vae.weight.zero_()
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                ulysses_degree=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _Magi2LikePipeline()
        loaded_prefixes: list[str] = []

        def fake_load_weights(_model, *, sources=None, **_kwargs):
            active = _model.weights_sources if sources is None else sources
            for src in active:
                loaded_prefixes.append(src.prefix)
                with torch.no_grad():
                    if src.prefix == "transformer.":
                        _model.transformer.weight.fill_(10.0 * (rank + 1))
                        _model.transformer.sinks.fill_(20.0 * (rank + 1))
                    elif src.prefix == "vae.":
                        _model.vae.weight.fill_(3.5)

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert torch.allclose(model.vae.weight, torch.full((2, 2), 3.5))
        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 10.0 * (rank + 1)))
        assert torch.allclose(model.transformer.sinks, torch.full((2, 2), 20.0 * (rank + 1)))
        assert loaded_prefixes == (["transformer.", "vae."] if rank == 0 else ["transformer."])
        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_skips_equal_shaped_ulysses_moe_shards_multiprocess(tmp_path):
    """Equal-shaped MoE shards under TP1 + Ulysses (MAGI-2 pattern) must not be overwritten by broadcast."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_ulysses_moe_shards,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_rank0_error(
    rank: int, world_size: int, rendezvous: str, temp_dir: str, use_dlo: bool
) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _ErrPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = nn.Linear(2, 2, bias=False, device="meta" if use_dlo else "cpu")
                self.vae = nn.Linear(2, 2, bias=False)
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            enable_distributed_layerwise_offload=use_dlo,
            dlo_use_allgather=False,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _ErrPipeline()

        def fake_plan(*_args, **_kwargs):
            return HostWeightPlanResult(
                HostWeightPlan(
                    backing_kind="checkpoint_mmap",
                    bindings={"transformer.weight": SimpleNamespace(file_path=os.path.join(temp_dir, "t.safetensors"))},
                    planned_source_prefixes=frozenset({"transformer."}),
                )
            )

        def fail_load_weights(*_args, **_kwargs):
            raise ValueError("simulated rank-0 checkpoint error")

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fail_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        expected_exc = ValueError if rank == 0 else RuntimeError
        with patch.object(loader_mod, "build_checkpoint_mmap_plan", fake_plan):
            with pytest.raises(expected_exc, match="simulated rank-0 checkpoint error"):
                loader.load_model(load_device="cpu", device=torch.device("cpu"))

        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_dlo", [False, True])
@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_rank0_load_error_propagates_to_peers_multiprocess(tmp_path, use_dlo: bool):
    """Rank-0 load failures on both non-DLO and DLO branches must fail peers cleanly instead of hanging."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / f'rendezvous_{int(use_dlo)}'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_rank0_error,
        args=(2, rendezvous, str(tmp_path), use_dlo),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_post_load_dtype_cast(
    rank: int, world_size: int, rendezvous: str, temp_dir: str
) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _Cosmos3LikeTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.time_embedder = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
                with torch.no_grad():
                    self.time_embedder.weight.zero_()

            def validate_loaded_weights(self, loaded: set[str]) -> None:
                assert "transformer.time_embedder.weight" in loaded

            def post_load_weights(self) -> None:
                self.time_embedder.to(torch.float32)

        class _Cosmos3LikePipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _vae_modules: ClassVar[list[str]] = ["vae"]
            _encoder_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                self.transformer = _Cosmos3LikeTransformer()
                self.vae = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                with torch.no_grad():
                    self.vae.weight.zero_()
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(os.path.join(temp_dir, "vae"), None, None, prefix="vae."),
                )

        od_config = _loader_config(
            dtype=torch.bfloat16,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=1,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _Cosmos3LikePipeline()
        load_calls: list[int] = []

        def fake_load_weights(_model, **_kwargs):
            load_calls.append(rank)
            with torch.no_grad():
                _model.transformer.time_embedder.weight.fill_(1.25)
                _model.vae.weight.fill_(2.5)
            _model.transformer.validate_loaded_weights({"transformer.time_embedder.weight"})
            _model.transformer.post_load_weights()

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert model.transformer.time_embedder.weight.dtype == torch.float32
        assert torch.allclose(model.transformer.time_embedder.weight, torch.full((4, 4), 1.25, dtype=torch.float32))
        assert torch.allclose(model.vae.weight, torch.full((2, 2), 2.5, dtype=torch.bfloat16))
        assert load_calls == [rank]
        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_post_load_dtype_cast_falls_back_multiprocess(tmp_path):
    """Post-load dtype changes on rank 0 (Cosmos3 time_embedder FP32 cast) must fall back without mismatch."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_post_load_dtype_cast,
        args=(2, rendezvous, str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()


def _mp_worker_non_hsdp_broadcast_whole_load_contract(
    rank: int, world_size: int, rendezvous: str, temp_dir: str, mode: str
) -> None:
    torch.set_num_threads(1)
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:

        class _ValidatedTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(4, 4))

            def validate_loaded_weights(self, loaded: set[str]) -> None:
                assert "transformer.weight" in loaded

        class _WholeLoadPipeline(nn.Module):
            _dit_modules: ClassVar[list[str]] = ["transformer"]
            _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
            _vae_modules: ClassVar[list[str]] = []
            _resident_modules: ClassVar[list[str]] = []

            def __init__(self):
                super().__init__()
                if mode == "validator":
                    self.transformer: nn.Module = _ValidatedTransformer()
                else:
                    self.transformer = nn.Linear(4, 4, bias=False)
                    self._fasth3 = SimpleNamespace()
                self.text_encoder = nn.Linear(4, 2, bias=False)
                self.weights_sources = (
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "transformer"), None, None, prefix="transformer."
                    ),
                    DiffusersPipelineLoader.ComponentSource(
                        os.path.join(temp_dir, "text_encoder"), None, None, prefix="text_encoder."
                    ),
                )

        od_config = _loader_config(
            dtype=torch.float32,
            parallel_config=SimpleNamespace(
                use_hsdp=False,
                data_parallel_size=1,
                sequence_parallel_size=world_size,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                text_encoder_tp_size=world_size,
                enable_expert_parallel=False,
            ),
            enable_broadcast_weight_load=True,
            quantization_config=None,
            diffusion_attention_schedule=None,
            model="unused",
        )
        loader = DiffusersPipelineLoader(LoadConfig(), od_config)
        model = _WholeLoadPipeline()
        load_sources: list[object] = []

        def fake_load_weights(_model, *, sources=None, **_kwargs):
            load_sources.append(sources)
            assert sources is None
            with torch.no_grad():
                _model.transformer.weight.fill_(7.5)
                _model.text_encoder.weight.fill_(10.0 * (rank + 1))

        loader._init_from_load_format = lambda *_a, **_kw: model  # type: ignore[method-assign]
        loader.load_weights = fake_load_weights  # type: ignore[method-assign]
        loader._process_weights_after_loading = lambda *_a, **_kw: None  # type: ignore[method-assign]
        loader._apply_skip_softmax_calibration = lambda *_a, **_kw: None  # type: ignore[method-assign]

        loader.load_model(load_device="cpu", device=torch.device("cpu"))

        assert load_sources == [None]
        assert torch.allclose(model.transformer.weight, torch.full((4, 4), 7.5))
        assert torch.allclose(model.text_encoder.weight, torch.full((2, 4), 10.0 * (rank + 1)))
        with open(os.path.join(temp_dir, f"rank_{rank}_ok"), "w") as f:
            f.write("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["fasth3", "validator"])
@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="requires torch.distributed gloo",
)
def test_non_hsdp_broadcast_skips_whole_load_contract_pipelines_multiprocess(tmp_path, mode: str):
    """Stream-fused whole-load adapters (MiniMax-H3) and partial validators (Cosmos3) must stay on per-rank load."""
    import torch.multiprocessing as mp

    rendezvous = f"file://{tmp_path / f'rendezvous_{mode}'}"
    mp.spawn(
        _mp_worker_non_hsdp_broadcast_whole_load_contract,
        args=(2, rendezvous, str(tmp_path), mode),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0_ok").exists()
    assert (tmp_path / "rank_1_ok").exists()
