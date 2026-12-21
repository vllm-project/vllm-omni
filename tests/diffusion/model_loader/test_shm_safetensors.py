# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and multi-rank tests for the /dev/shm ring safetensors loader."""

from __future__ import annotations

import hashlib
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

import vllm_omni.diffusion.model_loader.shm_safetensors as shm_mod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_test_shards(tmp_path: Path, count: int = 5) -> tuple[list[str], dict[str, torch.Tensor]]:
    files: list[str] = []
    expected: dict[str, torch.Tensor] = {}
    for idx in range(count):
        gen = torch.Generator().manual_seed(100 + idx)
        tensors = {
            f"layer.{idx}.bf16": torch.randn((32, 64), generator=gen).to(torch.bfloat16),
            f"layer.{idx}.fp16": torch.randn((16, 48), generator=gen).to(torch.float16),
            f"layer.{idx}.fp32": torch.randn((12, 16), generator=gen, dtype=torch.float32),
            f"layer.{idx}.i64": torch.randint(-100, 100, (17,), generator=gen, dtype=torch.int64),
            f"layer.{idx}.u8": torch.randint(0, 256, (25,), generator=gen, dtype=torch.uint8),
            f"layer.{idx}.skip_me": torch.full((8, 8), float(idx + 1), dtype=torch.float32),
        }
        if idx == 0:
            tensors["layer.0.empty"] = torch.empty((0, 4), dtype=torch.float32)
        path = tmp_path / f"model-{idx + 1:05d}-of-{count:05d}.safetensors"
        save_file(tensors, str(path))
        files.append(str(path))
        expected.update(tensors)
    return files, expected


def _tensor_digest(state: dict[str, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(str(t.dtype).encode("utf-8"))
        hasher.update(str(tuple(t.shape)).encode("utf-8"))
        if t.numel() > 0:
            hasher.update(t.view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def test_single_rank_ring_matches_safe_open_and_survives_wraparound(tmp_path: Path):
    files, expected = _write_test_shards(tmp_path, count=5)
    # Retain all yielded tensors in a list to prove ring wrap-around (5 shards
    # over 2 slots, small sub_read_bytes) never overwrites earlier tensors.
    loaded = dict(
        shm_mod.shm_ring_safetensors_weights_iterator(
            files,
            max_workers=2,
            sub_read_bytes=1024,
            max_gap_bytes=0,
            use_distributed_shm=False,
        )
    )
    assert set(loaded) == set(expected)
    for name, exp_tensor in expected.items():
        got = loaded[name]
        assert got.dtype == exp_tensor.dtype
        assert tuple(got.shape) == tuple(exp_tensor.shape)
        assert torch.equal(got, exp_tensor), f"Mismatch for {name}"


def test_header_pattern_filtering_skips_unmatched_tensors(tmp_path: Path):
    files, expected = _write_test_shards(tmp_path, count=3)
    loaded = dict(
        shm_mod.shm_ring_safetensors_weights_iterator(
            files,
            max_workers=2,
            weight_name_patterns=("*.bf16", "*.empty"),
            use_distributed_shm=False,
        )
    )
    want_keys = {k for k in expected if k.endswith((".bf16", ".empty"))}
    assert set(loaded) == want_keys
    for key in want_keys:
        assert torch.equal(loaded[key], expected[key])


def test_cgroup_memory_limit_clamps_slots_and_batch_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    files, expected = _write_test_shards(tmp_path, count=4)
    seen_workers: list[int] = []
    real_executor = shm_mod.ThreadPoolExecutor

    class _SpyExecutor(real_executor):
        def __init__(self, max_workers=None, *args, **kwargs):
            seen_workers.append(int(max_workers or 0))
            super().__init__(max_workers=max_workers, *args, **kwargs)

    monkeypatch.setattr(shm_mod, "cgroup_memory_limit_bytes", lambda: 20 * 1024**3)
    monkeypatch.setattr(shm_mod, "ThreadPoolExecutor", _SpyExecutor)
    loaded = dict(shm_mod.shm_ring_safetensors_weights_iterator(files, max_workers=4, use_distributed_shm=False))
    assert seen_workers == [2]
    assert set(loaded) == set(expected)


def test_env_flag_parsing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_OMNI_SHM_RING_WEIGHT_LOAD", raising=False)
    assert shm_mod.is_shm_ring_weight_load_enabled() is False
    for val in ("1", "true", "TRUE", "yes", " on "):
        monkeypatch.setenv("VLLM_OMNI_SHM_RING_WEIGHT_LOAD", val)
        assert shm_mod.is_shm_ring_weight_load_enabled() is True
    for val in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_OMNI_SHM_RING_WEIGHT_LOAD", val)
        assert shm_mod.is_shm_ring_weight_load_enabled() is False


def _gloo_worker(rank: int, world_size: int, port: int, files: list[str], single_file: str, expected_digests: dict):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # 1. Symmetric vs rank-asymmetric source agreement (no deadlock)
        sym_sources = [
            SimpleNamespace(
                prefix="transformer.",
                model_or_path="/m",
                subfolder="transformer",
                revision=None,
                weight_name_patterns=None,
            )
        ]
        if rank == 0:
            sources = sym_sources + [
                SimpleNamespace(
                    prefix="text_encoder.",
                    model_or_path="/m",
                    subfolder="text_encoder",
                    revision=None,
                    weight_name_patterns=None,
                )
            ]
        else:
            sources = list(sym_sources)
        flags = shm_mod.resolve_shared_shm_source_flags(sources)
        expect_shm = shm_mod._shm_identity() is not None
        assert flags[0] is expect_shm
        if rank == 0:
            assert flags[1] is False

        # 2. Multi-rank ring load with wrap-around (5 shards over 2 slots)
        ring_state = dict(
            shm_mod.shm_ring_safetensors_weights_iterator(
                files,
                max_workers=2,
                sub_read_bytes=1024,
                max_gap_bytes=0,
                use_distributed_shm=True,
            )
        )
        assert _tensor_digest(ring_state) == expected_digests["ring"]

        # 3. Single-file broadcast load
        single_state = shm_mod.load_safetensors_shm_broadcast(single_file, sub_read_bytes=1024)
        assert _tensor_digest(single_state) == expected_digests["single"]
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_shm_ring_and_broadcast_zero_leak(tmp_path: Path):
    files, expected_ring = _write_test_shards(tmp_path, count=5)
    single_file = str(tmp_path / "vae.safetensors")
    expected_single = {
        "enc.w": torch.randn((32, 32), dtype=torch.float32),
        "enc.bf16": torch.randn((16, 16)).to(torch.bfloat16),
        "enc.empty": torch.empty((0,), dtype=torch.uint8),
    }
    save_file(expected_single, single_file)
    expected_digests = {
        "ring": _tensor_digest(expected_ring),
        "single": _tensor_digest(expected_single),
    }
    before_shm = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    mp.spawn(
        _gloo_worker,
        args=(2, _free_port(), files, single_file, expected_digests),
        nprocs=2,
        join=True,
    )
    if os.path.isdir("/dev/shm"):
        after_shm = set(os.listdir("/dev/shm"))
        leaked = {name for name in (after_shm - before_shm) if name.startswith(("vllm_omni_ld_", "vllm_omni_sf_"))}
        assert leaked == set(), f"Leaked /dev/shm files: {leaked}"
    assert _tensor_digest(load_file(single_file, device="cpu")) == expected_digests["single"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
def test_diffusers_loader_routes_to_shm_ring_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.model_loader import diffusers_loader as loader_mod

    files, expected = _write_test_shards(tmp_path, count=2)
    od_config = SimpleNamespace(
        enable_multithread_weight_load=True,
        enable_broadcast_weight_load=False,
        num_weight_load_threads=2,
        parallel_config=SimpleNamespace(use_hsdp=False),
        quantization_config=None,
    )
    loader = loader_mod.DiffusersPipelineLoader(LoadConfig(), od_config)
    monkeypatch.setattr(loader, "_prepare_weights", lambda *_args, **_kwargs: (str(tmp_path), files, True))
    source = loader_mod.DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder=None,
        revision=None,
        prefix="transformer.",
        weight_name_patterns=("*.bf16",),
    )

    monkeypatch.setenv("VLLM_OMNI_SHM_RING_WEIGHT_LOAD", "1")
    with patch.object(
        loader_mod,
        "shm_ring_safetensors_weights_iterator",
        wraps=shm_mod.shm_ring_safetensors_weights_iterator,
    ) as spy:
        loaded = dict(loader._get_weights_iterator(source))
        spy.assert_called_once()
        assert spy.call_args.kwargs["weight_name_patterns"] == ("*.bf16",)
        assert spy.call_args.kwargs["max_workers"] == 2
    want = {f"transformer.{k}": v for k, v in expected.items() if k.endswith(".bf16")}
    assert set(loaded) == set(want)
    for k, v in want.items():
        assert torch.equal(loaded[k], v)
