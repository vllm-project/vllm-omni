# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Diffusion LoadConfig propagation, precedence, and fast-loader gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from vllm.config.load import LoadConfig

import vllm_omni.diffusion.model_loader.diffusers_loader as loader_mod
from vllm_omni.config.omni_config import extract_diffusion_stage_config_kwargs
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.vllm_config import build_diffusion_load_config, create_base_diffusion_vllm_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _write_dummy_safetensors_dir(tmp_path: Path) -> str:
    shard_path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(2, 2)}, str(shard_path))
    return str(tmp_path)


def test_diffusion_load_config_propagation_from_od_config_to_vllm_config():
    od_config = OmniDiffusionConfig(
        model="test-org/test-model",
        load_format="safetensors",
        download_dir="/tmp/hf-cache",
        safetensors_load_strategy="prefetch",
        safetensors_prefetch_num_threads=8,
        safetensors_prefetch_block_size=4 * 1024 * 1024,
        shuffle_safetensors_files=True,
        model_loader_extra_config={"num_threads": 6},
        ignore_patterns=["*.msgpack"],
        pt_load_map_location="cpu",
        use_tqdm_on_load=False,
    )
    load_cfg = build_diffusion_load_config(od_config)
    assert isinstance(load_cfg, LoadConfig)
    assert load_cfg.load_format == "safetensors"
    assert load_cfg.download_dir == "/tmp/hf-cache"
    assert load_cfg.safetensors_load_strategy == "prefetch"
    assert load_cfg.safetensors_prefetch_num_threads == 8
    assert load_cfg.safetensors_prefetch_block_size == 4 * 1024 * 1024
    assert load_cfg.shuffle_safetensors_files is True
    assert load_cfg.model_loader_extra_config == {"num_threads": 6}
    assert load_cfg.ignore_patterns == ["*.msgpack"]
    assert load_cfg.use_tqdm_on_load is False

    vllm_cfg = create_base_diffusion_vllm_config(torch.device("cpu"), od_config)
    assert vllm_cfg.load_config.load_format == "safetensors"
    assert vllm_cfg.load_config.safetensors_load_strategy == "prefetch"
    assert vllm_cfg.load_config.safetensors_prefetch_num_threads == 8
    assert vllm_cfg.load_config.shuffle_safetensors_files is True


def test_extract_diffusion_stage_config_kwargs_forwards_load_config_fields():
    extracted = extract_diffusion_stage_config_kwargs(
        {
            "model": "test-org/test-model",
            "load_format": "safetensors",
            "download_dir": "/tmp/dl",
            "safetensors_load_strategy": "eager",
            "safetensors_prefetch_num_threads": 6,
            "safetensors_prefetch_block_size": 1024 * 1024,
            "shuffle_safetensors_files": True,
            "use_tqdm_on_load": False,
        },
        stage_id=0,
    )
    assert extracted["load_format"] == "safetensors"
    assert extracted["download_dir"] == "/tmp/dl"
    assert extracted["safetensors_load_strategy"] == "eager"
    assert extracted["safetensors_prefetch_num_threads"] == 6
    assert extracted["safetensors_prefetch_block_size"] == 1024 * 1024
    assert extracted["shuffle_safetensors_files"] is True
    assert extracted["use_tqdm_on_load"] is False


def test_default_multithread_path_forwards_shuffle_and_threads(tmp_path, monkeypatch):
    model_dir = _write_dummy_safetensors_dir(tmp_path)
    od_config = OmniDiffusionConfig(
        model=model_dir,
        enable_multithread_weight_load=True,
        num_weight_load_threads=6,
        shuffle_safetensors_files=True,
    )
    load_cfg = build_diffusion_load_config(od_config)
    loader = DiffusersPipelineLoader(load_cfg, od_config=od_config)

    captured: dict = {}

    def _fake_mt(files, use_tqdm, max_workers=4, shuffle_safetensors_files=False):
        captured["files"] = files
        captured["use_tqdm"] = use_tqdm
        captured["max_workers"] = max_workers
        captured["shuffle_safetensors_files"] = shuffle_safetensors_files
        yield "weight", torch.zeros(2, 2)

    monkeypatch.setattr(loader_mod, "multi_thread_safetensors_weights_iterator", _fake_mt)

    src = DiffusersPipelineLoader.ComponentSource(model_or_path=model_dir, subfolder=None, revision=None)
    items = list(loader._get_weights_iterator(src))
    assert len(items) == 1
    assert captured["max_workers"] == 6
    assert captured["shuffle_safetensors_files"] is True


def test_explicit_safetensors_load_strategy_takes_precedence_over_default_multithread(tmp_path, monkeypatch):
    model_dir = _write_dummy_safetensors_dir(tmp_path)
    od_config = OmniDiffusionConfig(
        model=model_dir,
        enable_multithread_weight_load=True,  # Default True, but explicit strategy must win!
        safetensors_load_strategy="prefetch",
        safetensors_prefetch_num_threads=12,
        safetensors_prefetch_block_size=2 * 1024 * 1024,
        shuffle_safetensors_files=True,
    )
    load_cfg = build_diffusion_load_config(od_config)
    loader = DiffusersPipelineLoader(load_cfg, od_config=od_config)

    captured: dict = {}

    def _fake_seq(
        files,
        use_tqdm,
        safetensors_load_strategy,
        safetensors_prefetch_num_threads=4,
        safetensors_prefetch_block_size=1024,
        shuffle_safetensors_files=False,
    ):
        captured["strategy"] = safetensors_load_strategy
        captured["prefetch_threads"] = safetensors_prefetch_num_threads
        captured["prefetch_block_size"] = safetensors_prefetch_block_size
        captured["shuffle"] = shuffle_safetensors_files
        yield "weight", torch.zeros(2, 2)

    def _fail_mt(*args, **kwargs):
        raise AssertionError("multithread iterator must not override explicit safetensors_load_strategy")

    monkeypatch.setattr(loader_mod, "safetensors_weights_iterator", _fake_seq)
    monkeypatch.setattr(loader_mod, "multi_thread_safetensors_weights_iterator", _fail_mt)

    src = DiffusersPipelineLoader.ComponentSource(model_or_path=model_dir, subfolder=None, revision=None)
    items = list(loader._get_weights_iterator(src))
    assert len(items) == 1
    assert captured == {
        "strategy": "prefetch",
        "prefetch_threads": 12,
        "prefetch_block_size": 2 * 1024 * 1024,
        "shuffle": True,
    }


def test_explicit_safetensors_format_rejects_pt_only_checkpoint(tmp_path):
    # Only a .pt file exists; explicit safetensors/fastsafetensors must not silently fall back to .pt.
    torch.save({"weight": torch.zeros(2, 2)}, tmp_path / "diffusion_pytorch_model.bin")
    od_config = OmniDiffusionConfig(model=str(tmp_path), load_format="fastsafetensors")
    loader = DiffusersPipelineLoader(build_diffusion_load_config(od_config), od_config=od_config)
    src = DiffusersPipelineLoader.ComponentSource(model_or_path=str(tmp_path), subfolder=None, revision=None)
    with pytest.raises(RuntimeError, match="Cannot find any model weights"):
        list(loader._get_weights_iterator(src))


def test_fastsafetensors_eligibility_gates_reject_cpu_hsdp_multigpu_and_filtered(tmp_path, monkeypatch):
    model_dir = _write_dummy_safetensors_dir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # 1. CPU/offload loading rejected.
    od_cpu = OmniDiffusionConfig(model=model_dir, load_format="fastsafetensors")
    loader_cpu = DiffusersPipelineLoader(build_diffusion_load_config(od_cpu), od_config=od_cpu)
    loader_cpu._last_load_request = {"load_device": "cpu"}
    src = DiffusersPipelineLoader.ComponentSource(model_or_path=model_dir, subfolder=None, revision=None)
    with pytest.raises(ValueError, match="CPU/offload loading"):
        list(loader_cpu._get_weights_iterator(src))

    # 2. HSDP rejected.
    od_hsdp = OmniDiffusionConfig(
        model=model_dir,
        load_format="fastsafetensors",
        parallel_config=DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=2),
    )
    loader_hsdp = DiffusersPipelineLoader(build_diffusion_load_config(od_hsdp), od_config=od_hsdp)
    loader_hsdp._last_load_request = {"load_device": "cuda:0"}
    with pytest.raises(ValueError, match="HSDP loading is not supported"):
        list(loader_hsdp._get_weights_iterator(src))

    # 3. Multi-GPU rejected.
    od_multi = OmniDiffusionConfig(
        model=model_dir,
        load_format="instanttensor",
        num_gpus=2,
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
    )
    loader_multi = DiffusersPipelineLoader(build_diffusion_load_config(od_multi), od_config=od_multi)
    loader_multi._last_load_request = {"load_device": "cuda:0"}
    with pytest.raises(ValueError, match="multi-GPU diffusion"):
        list(loader_multi._get_weights_iterator(src))

    # 4. Tensor-name filtered loading rejected.
    od_ok = OmniDiffusionConfig(model=model_dir, load_format="fastsafetensors")
    loader_ok = DiffusersPipelineLoader(build_diffusion_load_config(od_ok), od_config=od_ok)
    loader_ok._last_load_request = {"load_device": "cuda:0"}
    filtered_src = DiffusersPipelineLoader.ComponentSource(
        model_or_path=model_dir, subfolder=None, revision=None, weight_name_patterns=("weight*",)
    )
    with pytest.raises(ValueError, match="tensor-name filtered loading"):
        list(loader_ok._get_weights_iterator(filtered_src))


def test_fastsafetensors_eligible_single_gpu_dispatches_to_vllm_iterator(tmp_path, monkeypatch):
    import vllm.model_executor.model_loader.weight_utils as vllm_weight_utils

    model_dir = _write_dummy_safetensors_dir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    called: dict = {}

    def _fake_fast(files, use_tqdm):
        called["files"] = files
        called["use_tqdm"] = use_tqdm
        yield "weight", torch.zeros(2, 2)

    monkeypatch.setattr(vllm_weight_utils, "fastsafetensors_weights_iterator", _fake_fast)

    od_config = OmniDiffusionConfig(model=model_dir, load_format="fastsafetensors", use_tqdm_on_load=False)
    loader = DiffusersPipelineLoader(build_diffusion_load_config(od_config), od_config=od_config)
    loader._last_load_request = {"load_device": "cuda:0"}
    src = DiffusersPipelineLoader.ComponentSource(model_or_path=model_dir, subfolder=None, revision=None)
    items = list(loader._get_weights_iterator(src))
    assert len(items) == 1
    assert called["use_tqdm"] is False
    assert len(called["files"]) == 1
