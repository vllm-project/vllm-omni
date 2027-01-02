# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and two-rank Gloo tests for Rank-0 lagged posix_fadvise page-cache eviction."""

from __future__ import annotations

import datetime
import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_sharded_component(root: Path, component: str, shards: dict[str, list[str]]) -> Path:
    comp_dir = root / component
    comp_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        save_file({name: torch.arange(4, dtype=torch.float32) for name in tensors}, str(comp_dir / shard_name))
        for tensor_name in tensors:
            weight_map[tensor_name] = shard_name
    (comp_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )
    return comp_dir


def _make_stub_pipeline(
    root: Path,
    *,
    dit_rank: int,
    dit_world: int,
    fadvise_lag: int | None,
    text_encoder_tp_size: int = 1,
    dit_group: object = "dit_group",
    text_encoder_group: object = None,
) -> MiniMaxH3ImagePipeline:
    pipe = object.__new__(MiniMaxH3ImagePipeline)
    pipe._dit_rank = dit_rank
    pipe._dit_world = dit_world
    pipe._dit_group = dit_group
    pipe.text_encoder_tp_size = text_encoder_tp_size
    pipe.text_encoder_group = text_encoder_group
    pipe._resolved_weight_roots = {}
    pipe._safetensors_fadvise_lag = fadvise_lag
    pipe.model_root = root
    pipe.weights_sources = [
        SimpleNamespace(model_or_path=str(root), subfolder="transformer", prefix="transformer."),
    ]
    if dit_rank < text_encoder_tp_size:
        pipe.weights_sources.append(
            SimpleNamespace(model_or_path=str(root), subfolder="text_encoder", prefix="text_encoder.")
        )
    pipe.pdd_heads_path = root / "pdd_fused_heads.safetensors"

    class _DummyComponent:
        def __init__(self, delay_s: float = 0.0) -> None:
            self.seen: list[str] = []
            self.delay_s = delay_s

        def load_weights(self, weights):
            names = set()
            for name, _tensor in weights:
                if self.delay_s > 0.0:
                    time.sleep(self.delay_s)
                self.seen.append(name)
                names.add(name)
            return names

    pipe.transformer = _DummyComponent()
    pipe.text_encoder = _DummyComponent()
    pipe.vae = SimpleNamespace(named_parameters=lambda: [])
    pipe.post_load_weights = lambda: None
    return pipe


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _two_rank_gloo_load_worker(
    rank: int,
    world_size: int,
    port: int,
    root_str: str,
    text_encoder_tp_size: int,
    fadvise_lag: int | None,
    rank1_delay_s: float,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=10),
    )
    try:
        dit_group = dist.new_group(ranks=[0, 1], backend="gloo")
        te_group = (
            SimpleNamespace(cpu_group=dist.new_group(ranks=list(range(text_encoder_tp_size)), backend="gloo"))
            if text_encoder_tp_size > 1
            else None
        )
        root = Path(root_str)
        pipe = _make_stub_pipeline(
            root,
            dit_rank=rank,
            dit_world=world_size,
            fadvise_lag=fadvise_lag,
            text_encoder_tp_size=text_encoder_tp_size,
            dit_group=dit_group,
            text_encoder_group=te_group,
        )
        if rank == 1 and rank1_delay_s > 0.0:
            pipe.transformer.delay_s = rank1_delay_s

        weights: list[tuple[str, torch.Tensor]] = [
            ("transformer.a0", torch.ones(4)),
            ("transformer.a1", torch.ones(4)),
            ("transformer.b0", torch.ones(4)),
            ("transformer.c0", torch.ones(4)),
        ]
        expected = {"transformer.a0", "transformer.a1", "transformer.b0", "transformer.c0"}
        if rank < text_encoder_tp_size:
            weights.extend(
                [
                    ("text_encoder.e0", torch.ones(4)),
                    ("text_encoder.e1", torch.ones(4)),
                    ("text_encoder.e2", torch.ones(4)),
                ]
            )
            expected.update({"text_encoder.e0", "text_encoder.e1", "text_encoder.e2"})

        loaded = pipe.load_weights(weights)
        assert loaded == expected
    finally:
        dist.destroy_process_group()


def test_build_component_shard_tracker_counts_tensors_per_shard(tmp_path: Path) -> None:
    comp_dir = _make_sharded_component(
        tmp_path,
        "transformer",
        {
            "shard-1.safetensors": ["w0", "w1"],
            "shard-2.safetensors": ["w2"],
        },
    )
    t2s, s_rem = MiniMaxH3ImagePipeline._build_component_shard_tracker([comp_dir])
    assert t2s == {
        "w0": str(comp_dir / "shard-1.safetensors"),
        "w1": str(comp_dir / "shard-1.safetensors"),
        "w2": str(comp_dir / "shard-2.safetensors"),
    }
    assert s_rem == {
        str(comp_dir / "shard-1.safetensors"): 2,
        str(comp_dir / "shard-2.safetensors"): 1,
    }


def test_component_weight_dirs_filters_by_source_prefix(tmp_path: Path) -> None:
    t_dir = _make_sharded_component(tmp_path / "src_t", "transformer", {"t0.safetensors": ["w0"]})
    e_dir = _make_sharded_component(tmp_path / "src_e", "text_encoder", {"e0.safetensors": ["e0"]})
    pipe = _make_stub_pipeline(tmp_path, dit_rank=0, dit_world=2, fadvise_lag=1, text_encoder_tp_size=1)
    pipe.model_root = tmp_path / "empty_root"
    pipe.weights_sources = [
        SimpleNamespace(model_or_path=str(tmp_path / "src_t"), subfolder="transformer", prefix="transformer."),
        SimpleNamespace(model_or_path=str(tmp_path / "src_e"), subfolder="text_encoder", prefix="text_encoder."),
    ]
    assert pipe._component_weight_dirs("transformer") == [t_dir]
    assert pipe._component_weight_dirs("text_encoder") == [e_dir]
    t2s, _ = MiniMaxH3ImagePipeline._build_component_shard_tracker(pipe._component_weight_dirs("transformer"))
    assert t2s == {"w0": str(t_dir / "t0.safetensors")}


@pytest.mark.parametrize(
    ("dit_world", "fadvise_lag", "expected_streaming_evictions"),
    [
        (1, 1, ["s0.safetensors", "s1.safetensors", "s2.safetensors"]),
        (2, 0, ["s0.safetensors", "s1.safetensors", "s2.safetensors"]),
        (2, 1, ["s0.safetensors", "s1.safetensors"]),
        (2, 2, ["s0.safetensors"]),
    ],
)
def test_rank0_streaming_eviction_respects_lag_and_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dit_world: int,
    fadvise_lag: int,
    expected_streaming_evictions: list[str],
) -> None:
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    _make_sharded_component(
        tmp_path,
        "transformer",
        {
            "s0.safetensors": ["a0", "a1"],
            "s1.safetensors": ["b0"],
            "s2.safetensors": ["c0"],
        },
    )
    pipe = _make_stub_pipeline(tmp_path, dit_rank=0, dit_world=dit_world, fadvise_lag=fadvise_lag)

    streaming_events: list[str] = []
    bulk_events: list[str] = []
    barriers: list[object] = []

    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (streaming_events.append(Path(sp).name), True)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_safetensors_page_cache",
        classmethod(lambda cls, dirs: (bulk_events.extend(d.name for d in dirs), len(list(dirs)))[1]),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    weights = [
        ("transformer.a0", torch.empty(1)),
        ("transformer.a1", torch.empty(1)),
        ("transformer.b0", torch.empty(1)),
        ("transformer.c0", torch.empty(1)),
    ]
    loaded = pipe.load_weights(weights)

    assert loaded == {"transformer.a0", "transformer.a1", "transformer.b0", "transformer.c0"}
    assert streaming_events == expected_streaming_evictions
    assert barriers == (["dit_group", "dit_group"] if dit_world > 1 else [])
    assert "transformer" in bulk_events


def test_nonzero_rank_never_evicts_page_cache_and_joins_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    _make_sharded_component(tmp_path, "transformer", {"s0.safetensors": ["a0"], "s1.safetensors": ["b0"]})
    pipe = _make_stub_pipeline(tmp_path, dit_rank=1, dit_world=2, fadvise_lag=1)

    evictions: list[str] = []
    barriers: list[object] = []
    trimmed: list[bool] = []

    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (evictions.append(sp), True)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_safetensors_page_cache",
        classmethod(lambda cls, dirs: (evictions.append("bulk"), 1)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_trim_host_heap",
        staticmethod(lambda: trimmed.append(True)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    pipe.load_weights([("transformer.a0", torch.empty(1)), ("transformer.b0", torch.empty(1))])

    assert evictions == []
    assert barriers == ["dit_group", "dit_group"]
    assert trimmed == [True]


def test_fadvise_disabled_when_lag_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_sharded_component(tmp_path, "transformer", {"s0.safetensors": ["a0"]})
    pipe = _make_stub_pipeline(tmp_path, dit_rank=0, dit_world=2, fadvise_lag=None)

    evictions: list[str] = []
    barriers: list[object] = []
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (evictions.append(sp), True)[1]),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    pipe.load_weights([("transformer.a0", torch.empty(1))])

    assert evictions == []
    assert barriers == []


@pytest.mark.parametrize(
    ("text_encoder_tp_size", "fadvise_lag", "rank1_delay_s"),
    [
        (1, 1, 0.0),
        (1, 0, 0.0),
        (1, None, 0.0),
        (2, 1, 0.0),
        (1, 1, 0.05),
    ],
)
def test_two_rank_gloo_load_weights_symmetric_barriers(
    tmp_path: Path,
    text_encoder_tp_size: int,
    fadvise_lag: int | None,
    rank1_delay_s: float,
) -> None:
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    _make_sharded_component(
        tmp_path,
        "transformer",
        {
            "s0.safetensors": ["a0", "a1"],
            "s1.safetensors": ["b0"],
            "s2.safetensors": ["c0"],
        },
    )
    _make_sharded_component(
        tmp_path,
        "text_encoder",
        {
            "e0.safetensors": ["e0"],
            "e1.safetensors": ["e1"],
            "e2.safetensors": ["e2"],
        },
    )
    port = _free_port()
    mp.spawn(
        _two_rank_gloo_load_worker,
        args=(2, port, str(tmp_path), text_encoder_tp_size, fadvise_lag, rank1_delay_s),
        nprocs=2,
        join=True,
    )
