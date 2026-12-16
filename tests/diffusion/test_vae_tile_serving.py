# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serving wiring for Hunyuan VaeTileRunner (RFC #10537 PR4)."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture
from torch._subclasses.fake_tensor import FakeTensorMode

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend, VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_serving import (
    build_hunyuan_example_tiles,
    derive_vae_tile_budget,
    setup_hunyuan_vae_tile_runner,
    vae_tile_runner_requested,
)
from vllm_omni.diffusion.worker.diffusion_worker import (
    CustomPipelineWorkerExtension,
    DiffusionWorker,
    _vae_tile_runtime_of,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _mock_device_sync(mocker: MockerFixture):
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.synchronize")


class _HunyuanLike(DistributedAutoencoderKLHunyuan):  # type: ignore[misc]
    """Minimal Hunyuan VAE stand-in that skips the real AutoencoderKLConv3D ctor."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.use_spatial_tiling = True
        self.decoder = torch.nn.Linear(4, 4, bias=False)
        self.vae_tile_runner = None
        self.tile_latent_min_size = 4
        self._tile_cfg = SimpleNamespace(latent_channels=4, ffactor_spatial=16)
        self.distributed_executor = None

    @property
    def config(self):
        return self._tile_cfg

    def attach_vae_tile_runner(self, runner):
        self.vae_tile_runner = runner

    def tile_split(self, z):
        return [TileTask(i, (i,), torch.zeros(1, 4, 1, 4, 4)) for i in range(4)], None


def test_vae_tile_runner_requested_defaults_off():
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    assert od.vae_tile_batch_size == 1
    assert od.vae_tile_graph is False
    assert not vae_tile_runner_requested(od)


def test_vae_tile_runner_requested_when_k_or_graph():
    assert vae_tile_runner_requested(OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=4))
    assert vae_tile_runner_requested(OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True))
    assert not vae_tile_runner_requested(
        SimpleNamespace(vae_use_tiling=False, vae_tile_batch_size=4, vae_tile_graph=False)
    )
    with pytest.raises(ValueError, match="vae_use_tiling"):
        OmniDiffusionConfig(model="x", vae_use_tiling=False, vae_tile_batch_size=4)


def test_od_config_rejects_graph_without_tiling():
    with pytest.raises(ValueError, match="vae_use_tiling"):
        OmniDiffusionConfig(model="x", vae_tile_graph=True)


def test_od_config_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="vae_tile_batch_size"):
        OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=0)


def test_derive_budget_subtracts_reserve(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=8 * 1024**3,
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"), reserve_bytes=2 * 1024**3, peak_headroom_bytes=1024)
    assert limit == 6 * 1024**3
    assert headroom == 1024


def test_setup_skips_when_not_requested(mocker: MockerFixture):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=1)
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=object()))
    assert setup_hunyuan_vae_tile_runner(worker) is None


def test_setup_skips_non_hunyuan_vae(mocker: MockerFixture):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=4)
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=object()))
    assert setup_hunyuan_vae_tile_runner(worker) is None


def test_wire_register_prepare_contract(mocker: MockerFixture):
    """CPU stand-in for the load_model wiring: attach → register → prepare."""
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    vae = _HunyuanLike()
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )

    backend = ControlledBackend(max_streams=4)
    runner = VaeTileRunner(
        decoder_identity="test-hunyuan",
        device="cpu",
        decode_fn=lambda x: x,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=True,
            capture_safe=False,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        limits=VaeTileLimits(batch_size=2),
        backend=backend,
    )
    vae.attach_vae_tile_runner(runner)
    worker.register_vae_tile_runner(
        runner,
        lambda: build_hunyuan_example_tiles(vae, worker.od_config, device=torch.device("cpu")),
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"))
    report = worker.prepare_vae_tile_runners(limit_bytes=limit, peak_headroom_bytes=headroom)

    assert vae.vae_tile_runner is runner
    assert runner.selected_n >= 1
    assert "prepared" in report
    assert _vae_tile_runtime_of(worker).has_runners
    assert runner.run is not None
    outs = runner.run(build_hunyuan_example_tiles(vae, worker.od_config, device=torch.device("cpu"))[0])
    assert len(outs) == 4


def test_build_examples_uses_tile_split():
    vae = _HunyuanLike()
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    examples = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"))
    assert len(examples) == 1
    assert len(examples[0]) == 4


def test_build_examples_balances_across_ranks():
    vae = _HunyuanLike()

    class _Exec:
        def _balance_tasks(self, task_list, num_rank):
            assigned: list[list[TileTask]] = [[] for _ in range(num_rank)]
            for i, task in enumerate(task_list):
                assigned[i % num_rank].append(task)
            return assigned

    vae.distributed_executor = _Exec()
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    local0 = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"), rank=0, world_size=2)[0]
    local1 = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"), rank=1, world_size=2)[0]
    assert len(local0) == 2
    assert len(local1) == 2
    assert {t.tile_id for t in local0}.isdisjoint({t.tile_id for t in local1})


def _setup_worker_with_fake_cuda_vae(mocker: MockerFixture, od_config: OmniDiffusionConfig):
    vae = _HunyuanLike()
    fake_param = SimpleNamespace(device=torch.device("cuda", 0), dtype=torch.float32)
    mocker.patch.object(vae.decoder, "parameters", return_value=iter([fake_param, fake_param]))
    with FakeTensorMode():
        tiles = [TileTask(i, (i,), torch.zeros(1, 4, 1, 4, 4, device=fake_param.device)) for i in range(4)]
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.build_hunyuan_example_tiles", return_value=[tiles])
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = od_config
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    return worker, vae


def test_setup_rocm_serial_backend_k4_succeeds_and_graph_k1_skips(mocker: MockerFixture):
    """ROCm returns EagerTileBackend (max_streams=1); setup must not crash."""
    mocker.patch.object(EagerTileBackend, "synchronize")
    api = mocker.Mock()
    api.memory_allocated.return_value = 10
    api.max_memory_allocated.return_value = 42
    mocker.patch("torch.get_device_module", return_value=api)
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        side_effect=lambda device, **kw: EagerTileBackend(device),
    )

    worker_k4, vae_k4 = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=4)
    )
    mocker.patch.object(vae_k4.decoder, "forward", side_effect=lambda x: x)
    report = setup_hunyuan_vae_tile_runner(worker_k4)
    api.reset_peak_memory_stats.assert_called_once_with(torch.device("cuda", 0))
    assert report is not None and not report.get("failed")
    assert vae_k4.vae_tile_runner is not None
    assert vae_k4.vae_tile_runner.contract.concurrent_safe is False
    assert vae_k4.vae_tile_runner.selected_n == 1

    worker_g1, vae_g1 = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True)
    )
    assert setup_hunyuan_vae_tile_runner(worker_g1) is None
    assert vae_g1.vae_tile_runner is None


def test_setup_detaches_and_unregisters_on_admission_failure(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=ControlledBackend(max_streams=4),
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    )
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=0,
    )
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report is not None and report.get("failed")
    assert report["failed"]["hunyuan-image3-rank0"]["report"]["limited_by"] == "memory"
    assert vae.vae_tile_runner is None
    assert not _vae_tile_runtime_of(worker).has_runners


def test_setup_detaches_and_unregisters_on_prepare_exception(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=ControlledBackend(max_streams=4),
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    )
    mocker.patch.object(worker, "prepare_vae_tile_runners", side_effect=RuntimeError("capture OOM"))
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report is not None and report.get("failed")
    assert report["failed"]["hunyuan-image3-rank0"]["error"] == "capture OOM"
    assert vae.vae_tile_runner is None
    assert not _vae_tile_runtime_of(worker).has_runners


def test_setup_honors_explicit_graph_under_enforce_eager(mocker: MockerFixture):
    backend = ControlledBackend(max_streams=4)
    mocker.patch.object(backend, "enable_graph", True, create=True)
    capture = mocker.patch.object(
        backend, "capture_replicas", return_value={"captured": {}, "capture_peak_bytes": 0}, create=True
    )
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=backend,
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker,
        OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True, enforce_eager=True),
    )
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report is not None and not report.get("failed")
    assert vae.vae_tile_runner is not None
    assert vae.vae_tile_runner.contract.capture_safe is True
    capture.assert_called_once()


@pytest.fixture
def image_vae(mocker: MockerFixture):
    from vllm_omni.diffusion.models.hunyuan_image3.layers.native import ResnetBlock

    mocker.patch("vllm_omni.diffusion.models.hunyuan_image3.autoencoder.ResnetBlock", ResnetBlock)
    mocker.patch.object(DistributedAutoencoderKLHunyuan, "init_distributed")
    vae = DistributedAutoencoderKLHunyuan.from_config(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": (32, 64),
            "layers_per_block": 1,
            "ffactor_spatial": 2,
            "ffactor_temporal": 2,
            "sample_size": 8,
            "sample_tsize": 4,
        }
    ).eval()
    vae.use_spatial_tiling = True
    vae.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")
    return vae


def _image_worker(vae, mocker, k=3):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(
        model="x",
        vae_use_tiling=True,
        vae_tile_batch_size=k,
        additional_config={"diffusion_kv_profile_height": 16, "diffusion_kv_profile_width": 16},
    )
    worker.model_runner = SimpleNamespace(pipeline=SimpleNamespace(vae=vae))
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory", return_value=10**12)
    return worker


@pytest.mark.parametrize("operation", ["encode", "decode"])
@pytest.mark.parametrize("height,width", [(1024, 1024), (768, 1024)])
def test_hunyuan_prepared_tiles_match_request_geometry(image_vae, operation, height, width):
    vae = image_vae
    vae.register_to_config(ffactor_spatial=16)
    vae.ffactor_spatial = 16
    vae.tile_sample_min_size = 384
    vae.tile_latent_min_size = 24
    config = {}
    if height != 1024:
        config = {"diffusion_kv_profile_height": height, "diffusion_kv_profile_width": width}
    od = SimpleNamespace(additional_config=config)
    prepared = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"), operation=operation)[0]
    if operation == "encode":
        requested, _ = vae.encode_tile_split(torch.zeros(1, 3, 1, height, width))
    else:
        requested, _ = vae.tile_split(torch.zeros(1, 16, 1, height // 16, width // 16))
    assert [t.tensor.shape for t in prepared] == [t.tensor.shape for t in requested]


@pytest.mark.parametrize(
    "step_execution,autocast_dtype,encode_dtype,decode_dtype",
    [
        (False, torch.float16, torch.float32, torch.float32),
        (True, torch.float16, torch.float32, torch.bfloat16),
        (False, None, torch.bfloat16, torch.bfloat16),
    ],
)
def test_hunyuan_tile_prepare_input_dtypes(
    image_vae, mocker, step_execution, autocast_dtype, encode_dtype, decode_dtype
):
    vae = image_vae.to(dtype=torch.bfloat16)
    worker = _image_worker(vae, mocker)
    worker.od_config.step_execution = step_execution
    worker.model_runner.pipeline.vae_autocast_dtype = autocast_dtype
    encode_split = mocker.spy(vae, "encode_tile_split")
    decode_split = mocker.spy(vae, "tile_split")
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        side_effect=[ControlledBackend(), ControlledBackend()],
    )
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report and not report["failed"] and len(report["prepared"]) == 2
    assert encode_split.call_args.args[0].dtype == encode_dtype
    assert decode_split.call_args.args[0].dtype == decode_dtype


@pytest.mark.parametrize("distributed", [False, True])
@torch.inference_mode()
def test_hunyuan_image_roundtrip_and_owned_outputs(image_vae, mocker, distributed):
    vae = image_vae
    worker = _image_worker(vae, mocker)
    generator = torch.Generator().manual_seed(7)
    image = torch.randn(1, 3, 16, 16, generator=generator)
    latent = torch.randn(1, 16, 1, 8, 8, generator=generator)
    native = vae.encode(image).latent_dist
    expected = vae.decode(latent).sample
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report and not report["failed"] and len(report["prepared"]) == 2
    enc, dec = vae.vae_tile_encode_runner, vae.vae_tile_runner
    assert enc.backend is not dec.backend
    assert (enc.contract.operation, dec.contract.operation) == ("encode", "decode")
    calls = []
    if distributed:

        def execute(tensor, operator, broadcast_result):
            tasks, grid = operator.split(tensor)
            calls.append(operator.exec_many)
            outputs = dict(operator.exec_many(tasks))
            return operator.merge({t.grid_coord: outputs[t.tile_id] for t in tasks}, grid)

        mocker.patch.object(vae, "is_distributed_enabled", return_value=True)
        vae.distributed_executor.execute = execute

    posterior = vae.encode(image).latent_dist
    actual = vae.decode(latent).sample
    assert calls == ([enc.run, dec.run] if distributed else [])
    for runner in (enc, dec):
        assert runner.last_run["tiles"] == 9
        assert runner.last_run["full_batches"] == 1
        assert runner.last_run["tail_batches"] == 4
    vae.encode(image + 1)
    vae.decode(latent + 1)
    torch.testing.assert_close(posterior.parameters, native.parameters, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        posterior.sample(torch.Generator().manual_seed(42)),
        native.sample(torch.Generator().manual_seed(42)),
        atol=1e-4,
        rtol=1e-4,
    )
    runtime = _vae_tile_runtime_of(worker)
    with runtime.weight_mutation("reload"):
        pass
    assert enc.generation == dec.generation == 1
    assert enc.prepared_report is dec.prepared_report is None


def test_temporal_chunks_stay_native(image_vae, mocker):
    vae = image_vae
    setup_hunyuan_vae_tile_runner(_image_worker(vae, mocker))
    cls = "vllm_omni.diffusion.models.hunyuan_image3.autoencoder.AutoencoderKLConv3D"
    for op in ("encode", "decode"):
        original = mocker.patch(f"{cls}.spatial_tiled_{op}")
        chunk = torch.zeros(1, 3, 4, 16, 16)
        getattr(vae, f"spatial_tiled_{op}")(chunk)
        original.assert_called_once_with(chunk)


@pytest.mark.parametrize("missing", ["encoder", "decoder"])
def test_single_operation_vae(image_vae, mocker, missing):
    delattr(image_vae, missing)
    report = setup_hunyuan_vae_tile_runner(_image_worker(image_vae, mocker))
    assert report and len(report["prepared"]) == 1
    assert (getattr(image_vae, "vae_tile_encode_runner", None) is None) == (missing == "encoder")
    assert (getattr(image_vae, "vae_tile_runner", None) is None) == (missing == "decoder")


def test_shared_budget_keeps_admitted_operation(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(1600 * 2**20, 2**30))
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report and set(report["failed"]) == {"hunyuan-image3-encode-rank0"}
    assert image_vae.vae_tile_runner.prepared_report is not None
    assert getattr(image_vae, "vae_tile_encode_runner", None) is None
    assert len(_vae_tile_runtime_of(worker).prepare()["prepared"]) == 1


def test_setup_preserves_batching_on_platform_without_graph(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    worker.od_config.vae_tile_graph = True
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report and len(report["prepared"]) == 2
    for runner in (image_vae.vae_tile_encode_runner, image_vae.vae_tile_runner):
        assert not runner.contract.capture_safe and runner.selected_n == 1
        assert runner.limits.batch_size == 3


@pytest.mark.parametrize("graph_available", [False, True])
def test_xpu_backend_uses_platform_graph_capability(mocker: MockerFixture, graph_available: bool):
    from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
    from vllm_omni.platforms.xpu.vae_tile_backend import XpuVaeTileBackend

    platform = SimpleNamespace(device_type="xpu", get_vae_tile_backend_cls=lambda: XpuVaeTileBackend)
    mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform", platform)
    mocker.patch.object(XpuVaeTileBackend, "graph_supported", return_value=graph_available)
    mocker.patch("torch.get_device_module", return_value=SimpleNamespace())
    backend = create_vae_tile_backend("xpu:0", enable_graph=True, max_streams=3)
    assert isinstance(backend, XpuVaeTileBackend)
    assert backend.enable_graph is graph_available
    assert backend.max_streams == 3
    assert not backend.allow_batch_and_streams
    assert isinstance(create_vae_tile_backend("cpu"), EagerTileBackend)


def test_platform_can_supply_its_own_backend(mocker: MockerFixture):
    from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend

    factory = mocker.Mock(return_value=ControlledBackend(max_streams=2))
    platform = SimpleNamespace(device_type="privateuseone", get_vae_tile_backend_cls=lambda: factory)
    mocker.patch("vllm_omni.diffusion.vae_tile_backend.current_omni_platform", platform)
    assert create_vae_tile_backend("privateuseone:0", max_streams=2) is factory.return_value
    factory.assert_called_once_with(torch.device("privateuseone:0"), max_streams=2, enable_graph=False)


def test_worker_shutdown_retires_both_runners_before_teardown(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    setup_hunyuan_vae_tile_runner(worker)
    runtime = _vae_tile_runtime_of(worker)
    runners = image_vae.vae_tile_runner, image_vae.vae_tile_encode_runner
    releases = [mocker.spy(r.backend, "release") for r in runners]
    teardown = mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env")
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
    drain = mocker.patch.object(worker, "_drain_vae_tile_outputs", side_effect=TimeoutError("still busy"))

    with pytest.raises(TimeoutError, match="still busy"):
        worker.shutdown()
    teardown.assert_not_called()
    assert worker.model_runner.pipeline.vae is image_vae and runtime.has_runners
    drain.side_effect = None
    worker.shutdown()
    worker.shutdown()
    assert not runtime.has_runners and worker.model_runner is None
    assert "_vae_tile_runtime" not in vars(worker)
    for release in releases:
        release.assert_called_once_with("close")
    teardown.assert_called_once()


def test_replace_pipeline_reregisters_both_operations_after_weight_change(image_vae, mocker):
    replacement = deepcopy(image_vae)
    worker = _image_worker(image_vae, mocker)
    setup_hunyuan_vae_tile_runner(worker)
    old = _vae_tile_runtime_of(worker)
    with old.weight_mutation("reload"):
        pass
    worker._weight_update_active = False
    worker.weight_transfer_engine = None
    mocker.patch("torch.accelerator.empty_cache")
    mocker.patch.object(worker, "_init_weight_transfer_engine")
    mocker.patch.object(worker, "init_lora_manager")

    def load(**kwargs):
        assert not old.has_runners
        worker.model_runner.pipeline = SimpleNamespace(vae=replacement)
        report = setup_hunyuan_vae_tile_runner(worker)
        assert report and len(report["prepared"]) == 2

    mocker.patch.object(worker, "load_model", side_effect=load)
    CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "HunyuanImage3Pipeline"})
    current = _vae_tile_runtime_of(worker)
    assert current is not old and current.has_runners
    assert replacement.vae_tile_runner.generation == replacement.vae_tile_encode_runner.generation == current.generation
    current.close()


def test_shutdown_aborts_open_tile_weight_session(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    setup_hunyuan_vae_tile_runner(worker)
    runtime = _vae_tile_runtime_of(worker)
    worker._weight_update_active = True
    worker.weight_transfer_engine = mocker.Mock()
    runtime.begin_weight_mutation("weight_update")
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.destroy_distributed_env")
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.shutdown_kv_connector")
    engine = worker.weight_transfer_engine
    worker.shutdown()
    engine.abort_weight_update.assert_called_once()
    assert not runtime.mutation_open and not runtime.has_runners


def test_prepare_drain_failure_keeps_both_registrations_for_retry(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    drain = mocker.patch.object(worker, "_drain_vae_tile_outputs", side_effect=TimeoutError("busy"))
    closed = mocker.spy(VaeTileRunner, "close")
    with pytest.raises(RuntimeError, match="Cannot safely fall back") as error:
        setup_hunyuan_vae_tile_runner(worker)
    assert isinstance(error.value.__cause__, TimeoutError)
    closed.assert_not_called()
    runtime = _vae_tile_runtime_of(worker)
    assert runtime.has_runners and runtime.gate.closed_reason is None
    assert drain.call_count == 2
    drain.side_effect = None
    runtime.close()
    assert closed.call_count == 2 and not runtime.has_runners


def test_prepare_failure_attempts_both_releases_before_aborting(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    decode = ControlledBackend()
    encode = ControlledBackend()
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend", side_effect=[decode, encode])
    mocker.patch.object(worker, "prepare_vae_tile_runners", side_effect=RuntimeError("prepare failed"))
    release = mocker.patch.object(decode, "release", side_effect=RuntimeError("release failed"))
    with pytest.raises(RuntimeError, match="Cannot safely fall back") as error:
        setup_hunyuan_vae_tile_runner(worker)
    assert str(error.value.__cause__) == "release failed"
    assert encode.releases == ["close"]
    runtime = _vae_tile_runtime_of(worker)
    assert runtime.has_runners
    release.side_effect = None
    runtime.close()
    assert release.call_count == 2 and encode.releases == ["close"]
    assert not runtime.has_runners


def test_encoder_receives_only_budget_left_after_decoder_capture(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    worker.od_config.vae_tile_graph = True
    runtime = _vae_tile_runtime_of(worker)
    runtime.margin_bytes = 0
    runtime.margin_ratio = 0.0
    decode, encode = ControlledBackend(), ControlledBackend()
    mocker.patch.object(decode, "enable_graph", True, create=True)
    mocker.patch.object(decode, "capture_replicas", return_value={"capture_peak_bytes": 9999}, create=True)
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend", side_effect=[decode, encode])
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(10000, 0))
    report = setup_hunyuan_vae_tile_runner(worker)
    assert report is not None
    first = report["prepared"]["hunyuan-image3-rank0"]
    assert first["predicted_peak_bytes"] < first["measured_peak_bytes"] == 9999
    second = report["failed"]["hunyuan-image3-encode-rank0"]["report"]
    assert second["limit_bytes"] == 1
    assert image_vae.vae_tile_runner is not None
    assert getattr(image_vae, "vae_tile_encode_runner", None) is None
