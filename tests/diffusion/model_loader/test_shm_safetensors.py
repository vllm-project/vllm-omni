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
from safetensors.torch import save_file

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


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _shm_entries() -> set[str]:
    if not os.path.isdir("/dev/shm"):
        return set()
    return {name for name in os.listdir("/dev/shm") if name.startswith("vllm_omni_ld_")}


def test_single_rank_ring_matches_safe_open_and_survives_wraparound(tmp_path: Path):
    files, expected = _write_test_shards(tmp_path, count=5)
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
        def __init__(self, max_workers=None, **kwargs):
            seen_workers.append(int(max_workers or 0))
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(shm_mod, "cgroup_memory_limit_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(shm_mod, "ThreadPoolExecutor", _SpyExecutor)
    loaded = dict(shm_mod.shm_ring_safetensors_weights_iterator(files, max_workers=4, use_distributed_shm=False))
    assert seen_workers == [2]
    assert _tensor_digest(loaded) == _tensor_digest(expected)


def _gloo_ring_worker(rank: int, world_size: int, port: int, files: list[str], expected_digest: str) -> None:
    _init_gloo(rank, world_size, port)
    try:
        sym_sources = [
            SimpleNamespace(
                prefix="transformer.",
                model_or_path=os.path.dirname(files[0]),
                subfolder="transformer",
                revision=None,
                weight_name_patterns=None,
            )
        ]
        if rank == 0:
            sources = [
                *sym_sources,
                SimpleNamespace(
                    prefix="text_encoder.",
                    model_or_path=os.path.dirname(files[0]),
                    subfolder="text_encoder",
                    revision=None,
                    weight_name_patterns=None,
                ),
            ]
        else:
            sources = list(sym_sources)
        flags = shm_mod.resolve_shared_shm_source_flags(sources)
        expect_shm = shm_mod._shm_identity() is not None
        assert flags[0] is expect_shm
        if rank == 0:
            assert flags[1] is False

        ring_state = dict(
            shm_mod.shm_ring_safetensors_weights_iterator(
                files,
                max_workers=2,
                sub_read_bytes=1024,
                max_gap_bytes=0,
                use_distributed_shm=True,
            )
        )
        assert _tensor_digest(ring_state) == expected_digest
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_shm_ring_zero_leak(tmp_path: Path):
    files, expected_ring = _write_test_shards(tmp_path, count=5)
    before = _shm_entries()
    mp.spawn(
        _gloo_ring_worker,
        args=(2, _free_port(), files, _tensor_digest(expected_ring)),
        nprocs=2,
        join=True,
    )
    assert (_shm_entries() - before) == set()


def _gloo_empty_source_worker(rank: int, world_size: int, port: int, model_dir: str) -> None:
    _init_gloo(rank, world_size, port)
    try:
        if rank == 0:
            sources = [
                SimpleNamespace(
                    prefix="transformer.",
                    model_or_path=model_dir,
                    subfolder="transformer",
                    revision=None,
                    weight_name_patterns=None,
                )
            ]
        else:
            sources = []
        flags = shm_mod.resolve_shared_shm_source_flags(sources)
        if rank == 0:
            assert flags == [False]
        else:
            assert flags == []
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_resolve_shared_flags_empty_rank_does_not_deadlock(tmp_path: Path):
    mp.spawn(_gloo_empty_source_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)


def _gloo_heterogeneous_cgroup_worker(
    rank: int, world_size: int, port: int, files: list[str], expected_digest: str
) -> None:
    _init_gloo(rank, world_size, port)
    try:
        fake_limit = (16 * 1024**3) if rank == 0 else (64 * 1024**3)
        with (
            patch.object(shm_mod, "cgroup_memory_limit_bytes", return_value=fake_limit),
            patch.object(shm_mod, "_LOW_MEM_BATCH_THRESHOLD", 32 * 1024**3),
        ):
            state = dict(
                shm_mod.shm_ring_safetensors_weights_iterator(
                    files,
                    max_workers=4,
                    sub_read_bytes=1024,
                    max_gap_bytes=0,
                    use_distributed_shm=True,
                )
            )
        assert _tensor_digest(state) == expected_digest
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_heterogeneous_cgroup_limits_use_single_plan(tmp_path: Path):
    files, expected = _write_test_shards(tmp_path, count=5)
    before = _shm_entries()
    mp.spawn(
        _gloo_heterogeneous_cgroup_worker,
        args=(2, _free_port(), files, _tensor_digest(expected)),
        nprocs=2,
        join=True,
    )
    assert (_shm_entries() - before) == set()


def _gloo_reader_error_worker(rank: int, world_size: int, port: int, files: list[str]) -> None:
    _init_gloo(rank, world_size, port)
    try:
        orig_pread_into = shm_mod._pread_into
        calls = 0

        def _failing_pread_into(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated SFS I/O failure")
            return orig_pread_into(*args, **kwargs)

        if rank == 0:
            with (
                patch.object(shm_mod, "_pread_into", side_effect=_failing_pread_into),
                pytest.raises(OSError, match="simulated SFS I/O failure"),
            ):
                list(
                    shm_mod.shm_ring_safetensors_weights_iterator(
                        files,
                        max_workers=2,
                        sub_read_bytes=1024,
                        max_gap_bytes=0,
                        use_distributed_shm=True,
                    )
                )
        else:
            with pytest.raises(RuntimeError, match="SHM ring reader rank 0 failed"):
                list(
                    shm_mod.shm_ring_safetensors_weights_iterator(
                        files,
                        max_workers=2,
                        sub_read_bytes=1024,
                        max_gap_bytes=0,
                        use_distributed_shm=True,
                    )
                )
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_reader_io_error_aborts_all_ranks_without_hang(tmp_path: Path):
    files, _ = _write_test_shards(tmp_path, count=4)
    before = _shm_entries()
    mp.spawn(_gloo_reader_error_worker, args=(2, _free_port(), files), nprocs=2, join=True)
    assert (_shm_entries() - before) == set()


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
