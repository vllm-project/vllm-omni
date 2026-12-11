# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU VaeTileBackend: streams, ownership, optional Graph, peaks (RFC #10537 PR3)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from tests.helpers.vae_tile_graph import assert_replica_ownership, assert_temporary_workspace_measured
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileBudget
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend, npu_graph_supported

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

NO_MARGIN = dict(margin_ratio=0.0, margin_bytes=0)


def _require_npu() -> torch.device:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("NPU required")
    return torch.device("npu", torch.npu.current_device())


def _contract(**kwargs) -> VaeTileContract:
    values = dict(
        operation="decode",
        batching_safe=True,
        concurrent_safe=True,
        capture_safe=False,
        mutable_state="none",
        resident_weights=True,
        weight_generation=0,
        autocast_dtype=None,
    )
    values.update(kwargs)
    return VaeTileContract(**values)


def _tiles(count: int, device: torch.device, shape=(1, 4, 1, 8, 8), start=0) -> list[TileTask]:
    return [
        TileTask(i, (i,), torch.randn(shape, device=device, dtype=torch.float32)) for i in range(start, start + count)
    ]


def _linear_decode(x: torch.Tensor) -> torch.Tensor:
    return x * 1.5 + 0.25


def _prepare(runner: VaeTileRunner, examples, limit: int):
    gate = DeviceSubmissionGate()
    with gate.authorize_capture("npu-test") as auth:
        return runner.prepare(examples, VaeTileBudget(limit), auth, **NO_MARGIN)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_graph_replicas_are_exclusive_across_slots():
    device = _require_npu()
    if not npu_graph_supported():
        pytest.skip("NPUGraph APIs unavailable")
    assert_replica_ownership(NpuVaeTileBackend(device, max_streams=3, enable_graph=True))


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_replica_cost_includes_temporary_workspace():
    device = _require_npu()
    assert_temporary_workspace_measured(NpuVaeTileBackend(device))


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_factory_selects_npu_backend():
    device = _require_npu()
    backend = create_vae_tile_backend(device, max_streams=4)
    assert isinstance(backend, NpuVaeTileBackend)
    assert backend.max_streams == 4


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_npu_eager_multi_stream_matches_serial():
    device = _require_npu()
    backend = NpuVaeTileBackend(device, max_streams=4, enable_graph=False)
    runner = VaeTileRunner(
        decoder_identity="npu-eager",
        device=device,
        decode_fn=_linear_decode,
        contract=_contract(concurrent_safe=True),
        limits=VaeTileLimits(batch_size=1, max_streams=4),
        backend=backend,
    )
    tasks = _tiles(8, device)
    report = _prepare(runner, [tasks], limit=10**12)
    assert report.selected_n >= 2

    oracle = {t.tile_id: _linear_decode(t.tensor).detach().clone() for t in tasks}
    outputs = runner.run(tasks)
    assert runner.last_run["active_slots"] == report.selected_n
    assert runner.last_run["streams_used"] >= 2
    assert runner.last_run["mode"] == "eager"

    owned = []
    for tid, got in outputs:
        assert torch.equal(got, oracle[tid])
        owned.append((tid, got.data_ptr(), got.detach().clone()))

    second = dict(runner.run(tasks))
    for tid, ptr, snapshot in owned:
        assert torch.equal(snapshot, second[tid])
        first = dict(outputs)[tid]
        assert first.data_ptr() == ptr
        assert torch.equal(first, snapshot)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_npu_graph_replay_if_supported():
    device = _require_npu()
    if not npu_graph_supported():
        with pytest.raises(RuntimeError, match="NPUGraph"):
            NpuVaeTileBackend(device, max_streams=2, enable_graph=True)
        pytest.skip("NPUGraph APIs unavailable on this torch_npu build")

    backend = NpuVaeTileBackend(device, max_streams=2, enable_graph=True)
    runner = VaeTileRunner(
        decoder_identity="npu-graph",
        device=device,
        decode_fn=_linear_decode,
        contract=_contract(concurrent_safe=True, capture_safe=True),
        limits=VaeTileLimits(batch_size=1, max_streams=2),
        backend=backend,
    )
    tasks = _tiles(4, device)
    report = _prepare(runner, [tasks], limit=10**12)
    assert report.selected_n >= 1
    assert runner.last_prepare_capture.get("capture_peak_bytes") is not None
    assert backend.last_capture_peak_bytes is not None

    eager = NpuVaeTileBackend(device, max_streams=1, enable_graph=False)
    eager_runner = VaeTileRunner(
        decoder_identity="npu-eager-ref",
        device=device,
        decode_fn=_linear_decode,
        contract=_contract(concurrent_safe=False, capture_safe=False),
        limits=VaeTileLimits(batch_size=1, max_streams=1),
        backend=eager,
    )
    _prepare(eager_runner, [tasks], limit=10**12)
    graph_out = dict(runner.run(tasks))
    eager_out = dict(eager_runner.run(tasks))
    for tid in graph_out:
        assert torch.allclose(graph_out[tid], eager_out[tid], rtol=1e-5, atol=1e-5)
    assert runner.last_run["mode"] == "graph"
    assert runner.last_run["graph_batches"] == runner.last_run["units"]
    assert runner.last_run["eager_batches"] == 0
    runner.invalidate("wake")
    for tid, value in runner.run(tasks):
        torch.testing.assert_close(value, eager_out[tid])
    assert runner.last_run["fallback_reason"] == "unprepared"
    assert runner.last_run["graph_batches"] == 0


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_npu_capture_requires_authorization_and_serving_never_captures():
    device = _require_npu()
    if not npu_graph_supported():
        pytest.skip("NPUGraph APIs unavailable")
    backend = NpuVaeTileBackend(device, max_streams=2, enable_graph=True)
    runner = VaeTileRunner(
        decoder_identity="npu-auth",
        device=device,
        decode_fn=_linear_decode,
        contract=_contract(concurrent_safe=True, capture_safe=True),
        limits=VaeTileLimits(batch_size=1),
        backend=backend,
    )
    tasks = _tiles(2, device)
    gate = DeviceSubmissionGate()
    with gate.authorize_capture("once") as auth:
        pass
    with pytest.raises(RuntimeError, match="revoked|serving-time"):
        runner.prepare([tasks], VaeTileBudget(10**12), auth, **NO_MARGIN)

    _prepare(runner, [tasks], limit=10**12)
    captured_before = {k: len(v) for k, v in backend._graphs.items()}
    runner.run(tasks)
    assert {k: len(v) for k, v in backend._graphs.items()} == captured_before


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_npu_rejects_k_and_n_combination_by_default():
    device = _require_npu()
    backend = NpuVaeTileBackend(device, max_streams=4, enable_graph=False, allow_batch_and_streams=False)
    runner = VaeTileRunner(
        decoder_identity="npu-combo-gate",
        device=device,
        decode_fn=_linear_decode,
        contract=_contract(concurrent_safe=True, batching_safe=True),
        limits=VaeTileLimits(batch_size=2, max_streams=4),
        backend=backend,
    )
    tasks = _tiles(8, device)
    with pytest.raises(RuntimeError, match="combination-qualified"):
        _prepare(runner, [tasks], limit=10**12)


class _ComponentHunyuanVAE(DistributedAutoencoderKLHunyuan):
    def init_distributed(self):
        self.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")


def _tiny_hunyuan_vae(device: torch.device) -> _ComponentHunyuanVAE:
    vae = _ComponentHunyuanVAE.from_config(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": (32, 64),
            "layers_per_block": 1,
            "ffactor_spatial": 2,
            "ffactor_temporal": 1,
            "sample_size": 8,
            "sample_tsize": 1,
            "only_decoder": True,
        }
    )
    vae = vae.to(device=device, dtype=torch.float32)
    vae.eval()
    vae.use_spatial_tiling = True
    return vae


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("enable_graph", [False, True])
def test_npu_hunyuan_tiny_decode_matches_native(enable_graph: bool):
    device = _require_npu()
    if enable_graph and not npu_graph_supported():
        pytest.skip("NPUGraph APIs unavailable")
    torch.manual_seed(0)
    z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)
    vae = _tiny_hunyuan_vae(device)
    tasks, _grid = vae.tile_split(z)
    assert len(tasks) > 1

    backend = NpuVaeTileBackend(device, max_streams=4, enable_graph=enable_graph)
    runner = VaeTileRunner(
        decoder_identity="hunyuan-npu",
        device=device,
        decode_fn=vae.decoder,
        contract=_contract(concurrent_safe=True, capture_safe=enable_graph),
        limits=VaeTileLimits(batch_size=1, max_streams=4),
        backend=backend,
    )
    report = _prepare(runner, [tasks], limit=10**12)
    assert report.selected_n >= 1
    if enable_graph:
        assert backend.last_capture_peak_bytes is not None

    run_out = dict(runner.run(tasks))
    native = {task.tile_id: vae.tile_exec(task).detach().clone() for task in tasks}
    for tid, expected in native.items():
        assert torch.allclose(run_out[tid], expected, rtol=1e-3, atol=1e-3)
    second = dict(runner.run(tasks))
    for tid, first in run_out.items():
        assert torch.equal(first, second[tid])
