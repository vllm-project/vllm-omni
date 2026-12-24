# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serving integration for image VAE tile runners."""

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
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeMixin,
    TileTask,
    dispatch_tiles,
)
from vllm_omni.diffusion.vae_tile_backend import EagerTileBackend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_serving import (
    _profile_hw,
    build_image_example_tiles,
    derive_vae_tile_budget,
    setup_vae_tile_runners,
)
from vllm_omni.diffusion.worker.diffusion_worker import (
    CustomPipelineWorkerExtension,
    DiffusionWorker,
)
from vllm_omni.diffusion.worker.utils import _vae_tile_runtime_of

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

    def tile_split(self, z):
        return [TileTask(i, (i,), torch.zeros(1, 4, 1, 4, 4)) for i in range(4)], None


@pytest.mark.parametrize("auto_batch,graph", [(True, False), (False, True), (True, True)])
def test_tile_batching_and_graph_are_independent(image_vae, mocker, auto_batch, graph):
    worker = _image_worker(image_vae, mocker, auto_batch=auto_batch)
    worker.od_config.vae_tile_graph = graph
    mocker.patch.object(ControlledBackend, "enable_graph", graph)
    assert len(setup_vae_tile_runners(worker)["prepared"]) == 2

    image_vae.encode(torch.randn(1, 3, 16, 16))
    image_vae.decode(torch.randn(1, 16, 1, 8, 8))
    for runner in (image_vae.vae_tile_encode_runner, image_vae.vae_tile_runner):
        assert runner.limits.batch_size == ("auto" if auto_batch else 1)
        assert runner.last_run["tiles"] == 9
        assert runner.last_run["units"] == (4 if auto_batch else 9)
        assert runner.last_run["graph_batches"] == (runner.last_run["units"] if graph else 0)


@pytest.mark.parametrize("flag", ["vae_tile_auto_batch", "vae_tile_graph"])
def test_od_config_validates_tile_flags(flag):
    with pytest.raises(ValueError, match="vae_use_tiling"):
        OmniDiffusionConfig(model="x", **{flag: True})
    with pytest.raises(TypeError, match=flag):
        OmniDiffusionConfig(model="x", vae_use_tiling=True, **{flag: "false"})


def test_derive_budget_subtracts_reserve(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=8 * 1024**3,
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"), reserve_bytes=2 * 1024**3, peak_headroom_bytes=1024)
    assert limit == 6 * 1024**3
    assert headroom == 1024


def test_setup_skips_when_not_requested(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    worker.od_config.vae_use_tiling = False
    assert setup_vae_tile_runners(worker) is None
    assert image_vae.vae_tile_runner is image_vae.vae_tile_encode_runner is None


def test_tiling_only_keeps_native_encode_and_decode(image_vae, mocker):
    from vllm_omni.diffusion.models.hunyuan_image3.autoencoder import AutoencoderKLConv3D

    worker = _image_worker(image_vae, mocker, auto_batch=False)
    prepare = mocker.spy(worker, "prepare_vae_tile_runners")
    encode = mocker.spy(AutoencoderKLConv3D, "spatial_tiled_encode")
    decode = mocker.spy(AutoencoderKLConv3D, "spatial_tiled_decode")

    assert setup_vae_tile_runners(worker) is None
    prepare.assert_not_called()
    assert "_vae_tile_runtime" not in vars(worker)
    image_vae.encode(torch.randn(1, 3, 16, 16))
    image_vae.decode(torch.randn(1, 16, 1, 8, 8))
    encode.assert_called_once()
    decode.assert_called_once()


def test_setup_skips_unsupported_vae(mocker: MockerFixture):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_auto_batch=True)
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=object()))
    assert setup_vae_tile_runners(worker) is None


def test_wire_register_prepare_contract(mocker: MockerFixture):
    """CPU stand-in for the load_model wiring: attach → register → prepare."""
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    vae = _HunyuanLike()
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )

    backend = ControlledBackend()
    runner = VaeTileRunner(
        runner_id="test-hunyuan",
        device="cpu",
        execute_fn=lambda x: x,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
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
        lambda: build_image_example_tiles(vae, worker.od_config, device=torch.device("cpu")),
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"))
    report = worker.prepare_vae_tile_runners(limit_bytes=limit, peak_headroom_bytes=headroom)

    assert vae.vae_tile_runner is runner
    assert runner.prepared_report is not None
    assert "prepared" in report
    assert _vae_tile_runtime_of(worker).has_runners
    assert runner.run is not None
    outs = runner.run(build_image_example_tiles(vae, worker.od_config, device=torch.device("cpu"))[0])
    assert len(outs) == 4


def test_http_pixel_limit_is_not_a_tile_profile_dimension(mocker: MockerFixture):
    config = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    mocker.patch.object(config, "max_generated_image_size", 1024**2, create=True)
    assert _profile_hw(config) == (1024, 1024)


def test_build_examples_uses_tile_split():
    vae = _HunyuanLike()
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    examples = build_image_example_tiles(vae, od, device=torch.device("cpu"))
    assert len(examples) == 1
    assert len(examples[0]) == 4


def test_build_examples_use_executor_local_assignment(mocker: MockerFixture):
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeExecutor

    vae = _HunyuanLike()
    executor = DistributedVaeExecutor.__new__(DistributedVaeExecutor)
    executor.parallel_size = 2
    executor.world_size = 3
    vae.distributed_executor = executor
    mocker.patch.object(vae, "is_distributed_enabled", return_value=True)
    assign = mocker.spy(executor, "local_tasks")
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    for rank, expected in enumerate(([0, 2], [1, 3], [])):
        executor.rank = rank
        local = build_image_example_tiles(vae, od, device=torch.device("cpu"))[0]
        assert [task.tile_id for task in local] == expected
    assert assign.call_count == 2


def _setup_worker_with_fake_cuda_vae(mocker: MockerFixture, od_config: OmniDiffusionConfig):
    vae = _HunyuanLike()
    fake_param = SimpleNamespace(device=torch.device("cuda", 0), dtype=torch.float32)
    mocker.patch.object(vae.decoder, "parameters", return_value=iter([fake_param, fake_param]))
    with FakeTensorMode():
        tiles = [TileTask(i, (i,), torch.zeros(1, 4, 1, 4, 4, device=fake_param.device)) for i in range(4)]
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.build_image_example_tiles", return_value=[tiles])
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = od_config
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    return worker, vae


def test_setup_rocm_honors_batching_without_graph_support(mocker: MockerFixture):
    mocker.patch.object(EagerTileBackend, "synchronize")
    api = mocker.Mock()
    api.memory_allocated.return_value = 10
    api.max_memory_allocated.return_value = 42
    mocker.patch("torch.get_device_module", return_value=api)
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        side_effect=lambda device, **kw: EagerTileBackend(device),
    )

    worker_eager, vae_eager = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_auto_batch=True)
    )
    mocker.patch.object(vae_eager.decoder, "forward", side_effect=lambda x: x)
    report = setup_vae_tile_runners(worker_eager)
    api.reset_peak_memory_stats.assert_called_with(torch.device("cuda", 0))
    assert report is not None and not report.get("failed")
    assert vae_eager.vae_tile_runner is not None
    assert vae_eager.vae_tile_runner.prepared_report is not None

    worker_graph, vae_graph = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True)
    )
    prepare = mocker.spy(worker_graph, "prepare_vae_tile_runners")
    assert setup_vae_tile_runners(worker_graph) is None
    prepare.assert_not_called()
    assert vae_graph.vae_tile_runner is None


@pytest.mark.parametrize("free", [0, 2 * 1024**3])
def test_setup_skips_calibration_without_budget(mocker: MockerFixture, free):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=ControlledBackend(),
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_auto_batch=True)
    )
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=free,
    )
    register = mocker.spy(worker, "register_vae_tile_runner")
    examples = mocker.patch("vllm_omni.diffusion.vae_tile_serving.build_image_example_tiles")
    assert setup_vae_tile_runners(worker) is None
    register.assert_not_called()
    examples.assert_not_called()
    assert vae.vae_tile_runner is None
    assert not _vae_tile_runtime_of(worker).has_runners


def test_setup_detaches_and_unregisters_on_prepare_exception(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=ControlledBackend(),
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker, OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_auto_batch=True)
    )
    mocker.patch.object(worker, "prepare_vae_tile_runners", side_effect=RuntimeError("capture OOM"))
    retire = mocker.spy(worker, "unregister_vae_tile_runners")
    report = setup_vae_tile_runners(worker)
    retire.assert_called_once_with({"hunyuan-image3-rank0"})
    assert report is not None and report.get("failed")
    assert report["failed"]["hunyuan-image3-rank0"]["error"] == "capture OOM"
    assert vae.vae_tile_runner is None
    assert "_vae_tile_runtime" not in vars(worker)


def test_setup_honors_explicit_graph_under_enforce_eager(mocker: MockerFixture):
    backend = ControlledBackend()
    mocker.patch.object(backend, "enable_graph", True, create=True)
    capture = mocker.patch.object(backend, "capture", return_value=0, create=True)
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        return_value=backend,
    )
    worker, vae = _setup_worker_with_fake_cuda_vae(
        mocker,
        OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True, enforce_eager=True),
    )
    report = setup_vae_tile_runners(worker)
    assert report is not None and not report.get("failed")
    assert vae.vae_tile_runner is not None
    assert vae.vae_tile_runner.contract.capture_safe is True
    capture.assert_called_once()


@pytest.fixture
def image_vae(mocker: MockerFixture):
    from vllm_omni.diffusion.models.hunyuan_image3.layers.native import ResnetBlock

    mocker.patch("vllm_omni.diffusion.models.hunyuan_image3.autoencoder.ResnetBlock", ResnetBlock)
    mocker.patch.object(DistributedAutoencoderKLHunyuan, "init_distributed")
    vae = _small_vae()
    vae.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")
    return vae


def _small_vae():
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
    return vae


def _image_worker(vae, mocker, *, auto_batch=True):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
        side_effect=lambda *args, **kwargs: ControlledBackend(),
    )
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(
        model="x",
        vae_use_tiling=True,
        vae_tile_auto_batch=auto_batch,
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
    prepared = build_image_example_tiles(vae, od, device=torch.device("cpu"), operation=operation)[0]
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
    report = setup_vae_tile_runners(worker)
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
    report = setup_vae_tile_runners(worker)
    assert report and not report["failed"] and len(report["prepared"]) == 2
    enc, dec = vae.vae_tile_encode_runner, vae.vae_tile_runner
    assert enc.backend is not dec.backend
    assert (enc.contract.operation, dec.contract.operation) == ("encode", "decode")
    calls = []
    if distributed:

        def execute(tensor, operator, broadcast_result):
            tasks, grid = operator.split(tensor)
            calls.append(operator.runner)
            outputs = dict(dispatch_tiles(tasks, operator.exec, operator.runner))
            return operator.merge({t.grid_coord: outputs[t.tile_id] for t in tasks}, grid)

        mocker.patch.object(vae, "is_distributed_enabled", return_value=True)
        vae.distributed_executor.execute = execute

    posterior = vae.encode(image).latent_dist
    actual = vae.decode(latent).sample
    assert calls == ([enc, dec] if distributed else [])
    for runner in (enc, dec):
        assert runner.last_run["tiles"] == 9
        assert runner.last_run["full_batches"] == 4
        assert runner.last_run["tail_batches"] == 0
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
    torch.testing.assert_close(vae.decode(latent).sample, expected)
    assert dec.last_run["fallback_reason"] == "unprepared"


def test_temporal_chunks_stay_native(image_vae, mocker):
    vae = image_vae
    setup_vae_tile_runners(_image_worker(vae, mocker))
    cls = "vllm_omni.diffusion.models.hunyuan_image3.autoencoder.AutoencoderKLConv3D"
    for op in ("encode", "decode"):
        original = mocker.patch(f"{cls}.spatial_tiled_{op}")
        chunk = torch.zeros(1, 3, 4, 16, 16)
        getattr(vae, f"spatial_tiled_{op}")(chunk)
        original.assert_called_once_with(chunk)


@pytest.mark.parametrize("missing", ["encoder", "decoder"])
def test_single_operation_vae(image_vae, mocker, missing):
    delattr(image_vae, missing)
    report = setup_vae_tile_runners(_image_worker(image_vae, mocker))
    assert report and len(report["prepared"]) == 1
    assert (getattr(image_vae, "vae_tile_encode_runner", None) is None) == (missing == "encoder")
    assert (getattr(image_vae, "vae_tile_runner", None) is None) == (missing == "decoder")


def test_shared_budget_keeps_admitted_operation(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(1600 * 2**20, 2**30))
    report = setup_vae_tile_runners(worker)
    assert report and set(report["failed"]) == {"hunyuan-image3-encode-rank0"}
    assert image_vae.vae_tile_runner.prepared_report is not None
    assert getattr(image_vae, "vae_tile_encode_runner", None) is None
    assert len(_vae_tile_runtime_of(worker).prepare()["prepared"]) == 1


def test_setup_preserves_batching_on_platform_without_graph(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    worker.od_config.vae_tile_graph = True
    report = setup_vae_tile_runners(worker)
    assert report and len(report["prepared"]) == 2
    for runner in (image_vae.vae_tile_encode_runner, image_vae.vae_tile_runner):
        assert not runner.contract.capture_safe and runner.prepared_report is not None
        assert runner.limits.batch_size == "auto"


def test_worker_shutdown_retires_both_runners_before_teardown(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    setup_vae_tile_runners(worker)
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
    setup_vae_tile_runners(worker)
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
        report = setup_vae_tile_runners(worker)
        assert report and len(report["prepared"]) == 2

    mocker.patch.object(worker, "load_model", side_effect=load)
    CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "HunyuanImage3Pipeline"})
    current = _vae_tile_runtime_of(worker)
    assert current is not old and current.has_runners
    assert replacement.vae_tile_runner.generation == replacement.vae_tile_encode_runner.generation == current.generation
    current.close()


def test_shutdown_aborts_open_tile_weight_session(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    setup_vae_tile_runners(worker)
    runtime = _vae_tile_runtime_of(worker)
    worker._weight_update_active = False
    worker.weight_transfer_engine = mocker.Mock()
    worker.start_weight_update()
    assert runtime.mutation_open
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
        setup_vae_tile_runners(worker)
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
        setup_vae_tile_runners(worker)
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
    mocker.patch.object(decode, "capture", return_value=9999, create=True)
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend", side_effect=[decode, encode])
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(10000, 0))
    report = setup_vae_tile_runners(worker)
    assert report is not None
    first = report["prepared"]["hunyuan-image3-rank0"]
    assert first["predicted_peak_bytes"] < first["measured_peak_bytes"] == 9999
    second = report["failed"]["hunyuan-image3-encode-rank0"]["report"]
    assert second["limit_bytes"] == 1
    assert image_vae.vae_tile_runner is not None
    assert getattr(image_vae, "vae_tile_encode_runner", None) is None


@pytest.mark.parametrize("ndim", [4, 5])
def test_generic_vae_auto_batch_without_model_registration(mocker, ndim):
    conv = torch.nn.Conv2d if ndim == 4 else torch.nn.Conv3d

    class ImageVae(DistributedVaeMixin):
        supports_tile_batch_decode = True
        supports_tile_batch_encode = True
        tile_input_ndim = ndim
        config = SimpleNamespace(block_out_channels=(8, 16), in_channels=3, latent_channels=2, scaling_factor=0.5)
        encoder = conv(3, 2, 1)
        decoder = conv(2, 3, 1)

        def tile_split(self, x):
            return [TileTask(i, (i,), part) for i, part in enumerate(x.chunk(4, dim=-1))], None

        def tile_merge(self, tiles, grid):
            return torch.cat([tiles[(i,)] for i in range(4)], dim=-1)

        encode_tile_split = tile_split
        encode_tile_merge = tile_merge

    vae = ImageVae()
    worker = _image_worker(vae, mocker)
    report = setup_vae_tile_runners(worker)
    assert report and not report["failed"]
    for op, channels, side, runner in (
        ("encode", 3, 16, vae.vae_tile_encode_runner),
        ("decode", 2, 8, vae.vae_tile_runner),
    ):
        x = torch.randn(1, channels, *((1,) if ndim == 5 else ()), side, side)
        forward = vae.encoder if op == "encode" else vae.decoder
        assert list(runner.prepared_report.batch_sizes.values()) == [4]
        torch.testing.assert_close(getattr(vae, f"execute_tiled_{op}")(x), forward(x))
        assert runner.last_run["units"] == 1


def test_custom_image_example_and_forward(mocker):
    class ImageVae(DistributedVaeMixin):
        supports_tile_batch_decode = True
        tile_input_ndim = 4
        decoder = torch.nn.Conv2d(2, 3, 1)
        post_quant_conv = torch.nn.Conv2d(2, 2, 1)

        def build_tile_example(self, operation, h, w, *, device, dtype):
            assert operation == "decode"
            return torch.zeros(1, 2, h // 2, w // 2, device=device, dtype=dtype)

        def tile_split(self, x):
            return [TileTask(i, (i,), part) for i, part in enumerate(x.split(3, dim=-1))], None

        def tile_merge(self, tiles, grid):
            return torch.cat([tiles[(i,)] for i in range(len(tiles))], dim=-1)

        def decode_tile_batch(self, x):
            return self.decoder(self.post_quant_conv(x))

    vae = ImageVae()
    worker = _image_worker(vae, mocker)
    x = torch.randn(1, 2, 8, 8)
    native = mocker.Mock(return_value=x)
    assert vae.execute_tiled_decode(x, native) is x
    assert setup_vae_tile_runners(worker)["prepared"]
    torch.testing.assert_close(vae.execute_tiled_decode(x, native), vae.decode_tile_batch(x))
    assert vae.vae_tile_runner.last_run["units"] == 2
    native.assert_called_once_with(x)
    changed = x.double()
    assert vae.execute_tiled_decode(changed, native) is x
    native.assert_called_with(changed)
    assert vae.execute_tiled_encode(x, native) is x


@pytest.mark.parametrize("tags", [None, ["weights"], ["weights", "kv_cache"]])
@torch.inference_mode()
def test_awake_dit_keeps_prepared_tiles_on_broadcast_wake(image_vae, mocker, tags):
    worker = _image_worker(image_vae, mocker)
    assert len(setup_vae_tile_runners(worker)["prepared"]) == 2
    runtime = _vae_tile_runtime_of(worker)
    runners = (image_vae.vae_tile_encode_runner, image_vae.vae_tile_runner)
    reports = [runner.prepared_report for runner in runners]
    generation = runtime.generation
    drain = mocker.spy(worker, "_drain_vae_tile_outputs")
    wake = mocker.patch.object(worker, "_wake_up", return_value=True)

    assert worker.wake_up(tags)
    drain.assert_called_once()
    wake.assert_called_once_with(tags)
    assert runtime.generation == generation

    image_vae.encode(torch.randn(1, 3, 16, 16))
    image_vae.decode(torch.randn(1, 16, 1, 8, 8))
    for runner, report in zip(runners, reports):
        assert runner.prepared_report is report
        assert runner.generation == generation
        assert runner.last_run["fallback_reason"] is None
        assert runner.last_run["eager_batches"] == 4


@pytest.mark.parametrize("layout", ["larger", "transposed"])
def test_off_profile_requests_bypass_packing_and_return_to_prepared_shape(image_vae, mocker, layout):
    vae = image_vae
    sample = torch.randn(1, 16, 1, 12, 12) if layout == "larger" else torch.randn(1, 16, 1, 8, 8).transpose(-1, -2)
    expected = vae.decode(sample).sample
    setup_vae_tile_runners(_image_worker(vae, mocker))
    runner = vae.vae_tile_runner
    vae.decode(torch.randn(1, 16, 1, 8, 8))
    assert runner.last_run["units"] > 0
    pack = mocker.spy(runner, "pack")
    torch.testing.assert_close(vae.decode(sample).sample, expected)
    pack.assert_not_called()
    assert runner.last_run["fallback_reason"] == "profile_miss"
    assert runner.last_run["mode"] == "native"
    assert runner.last_run["units"] == runner.last_run["graph_batches"] == 0
    vae.decode(torch.randn(1, 16, 1, 8, 8))
    assert runner.last_run["units"] == 4


@pytest.mark.parametrize("operation", ["encode", "decode"])
@torch.inference_mode()
def test_native_fallback_requires_successful_cleanup(image_vae, mocker, operation):
    worker = _image_worker(image_vae, mocker)
    worker._weight_update_active = False
    mocker.patch.object(worker, "_get_weight_transfer_engine", return_value=mocker.Mock())
    sample = torch.randn(1, 3, 16, 16) if operation == "encode" else torch.randn(1, 16, 1, 8, 8)
    forward = getattr(image_vae, operation)
    assert not setup_vae_tile_runners(worker)["failed"]
    runner = image_vae.vae_tile_encode_runner if operation == "encode" else image_vae.vae_tile_runner
    worker.start_weight_update()
    mocker.patch.object(runner.backend, "release", side_effect=RuntimeError("release failed"))
    worker.finish_weight_update()
    native = mocker.spy(image_vae.encoder if operation == "encode" else image_vae.decoder, "forward")
    with pytest.raises(RuntimeError, match="failed backend cleanup"):
        forward(sample)
    native.assert_not_called()


def test_setup_uses_current_generation(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    runtime = _vae_tile_runtime_of(worker)
    with runtime.weight_mutation("reload"):
        pass
    setup_vae_tile_runners(worker)
    assert image_vae.vae_tile_runner.generation == image_vae.vae_tile_encode_runner.generation == 1


def test_idle_rank_skips_device_probe(image_vae, mocker):
    worker = _image_worker(image_vae, mocker)
    image_vae.distributed_executor = SimpleNamespace(rank=1, parallel_size=2, local_tasks=lambda tasks: [])
    mocker.patch.object(image_vae, "is_distributed_enabled", return_value=True)
    measure = mocker.spy(ControlledBackend, "measure")
    report = setup_vae_tile_runners(worker)
    assert not report["prepared"]
    measure.assert_not_called()
    assert "_vae_tile_runtime" not in vars(worker)


@pytest.mark.parametrize("fixed", [None, 0, 8 * 2**30])
def test_only_pending_paged_kv_reduces_tile_budget(image_vae, mocker, fixed):
    from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
    from vllm_omni.diffusion.vae_tile_serving import reprepare_vae_tile_runners

    worker = _image_worker(image_vae, mocker)
    worker.device = torch.device("cpu")
    worker.od_config.diffusion_kv_mode = DiffusionKVCacheMode.PAGED_SCHEDULER
    worker.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_memory_bytes=fixed))
    worker.model_runner.kv_cache_config = None
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory", return_value=10 * 2**30)
    report = setup_vae_tile_runners(worker)
    if fixed:
        assert report is None
        assert image_vae.vae_tile_runner is None
        assert image_vae.vae_tile_encode_runner is None
        worker.model_runner.kv_cache_config = object()
        report = setup_vae_tile_runners(worker)
    assert report and len(report["prepared"]) == 2
    worker.model_runner.kv_cache_config = object()
    reprepare_vae_tile_runners(worker)
    assert _vae_tile_runtime_of(worker).budget.limit_bytes == 9 * 2**30


def _mixed_tile_rank(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.models.hunyuan_image3.layers.native import ResnetBlock

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(13)
        world = SimpleNamespace(device_group=dist.group.WORLD, cpu_group=dist.group.WORLD)
        with (
            patch(
                "vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor.get_world_group",
                return_value=world,
            ),
            patch("vllm_omni.diffusion.models.hunyuan_image3.autoencoder.ResnetBlock", ResnetBlock),
        ):
            vae = _small_vae()
        image = torch.randn(1, 3, 16, 16)
        latent = torch.randn(1, 16, 1, 8, 8)
        expected = vae.encode(image).latent_dist.parameters
        expected_decode = vae.decode(latent).sample
        vae.use_tiling = False
        config = OmniDiffusionConfig(
            additional_config={"diffusion_kv_profile_height": 16, "diffusion_kv_profile_width": 16},
        )
        config.parallel_config.vae_patch_parallel_size = 2
        assert not config.vae_use_tiling
        pipeline = SimpleNamespace(vae=vae)
        with (
            patch.object(registry.DiffusionModelRegistry, "_try_load_model_cls", return_value=lambda **kw: pipeline),
            patch.object(registry.current_omni_platform, "apply_diffusion_model_patches"),
        ):
            registry.initialize_model(config)
        assert config.vae_use_tiling and vae.use_tiling and not config.vae_tile_graph
        worker = DiffusionWorker.__new__(DiffusionWorker)
        worker.rank = rank
        worker.model_runner = SimpleNamespace(pipeline=pipeline)
        worker.od_config = config
        with (
            patch.object(worker, "prepare_vae_tile_runners") as prepare,
            patch.object(vae, "encode_tile_exec", wraps=vae.encode_tile_exec) as encode,
            patch.object(vae, "tile_exec", wraps=vae.tile_exec) as decode,
        ):
            assert setup_vae_tile_runners(worker) is None
            prepare.assert_not_called()
            torch.testing.assert_close(vae.encode(image).latent_dist.parameters, expected)
            torch.testing.assert_close(vae.decode(latent).sample, expected_decode)
            assert encode.called and decode.called

        config.vae_tile_auto_batch = True
        with (
            patch(
                "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
                return_value=0 if rank else 10**12,
            ),
            patch(
                "vllm_omni.diffusion.vae_tile_serving.create_vae_tile_backend",
                side_effect=lambda *a, **kw: ControlledBackend(),
            ),
            patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.synchronize"),
        ):
            setup_vae_tile_runners(worker)
        runner = vae.vae_tile_encode_runner
        decoder = vae.vae_tile_runner
        assert (runner is None) == (rank == 1)
        assert (decoder is None) == (rank == 1)
        actual = vae.encode(image).latent_dist.parameters
        decoded = vae.decode(latent).sample
        torch.testing.assert_close(decoded, expected_decode, atol=1e-4, rtol=1e-4)
        if decoder is not None:
            assert 0 < decoder.last_run["tiles"] < 9
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        if runner is not None:
            assert 0 < runner.last_run["tiles"] < 9
            with (
                patch.object(runner.backend, "release", side_effect=RuntimeError("release failed")),
                pytest.raises(RuntimeError, match="release failed"),
            ):
                runner.invalidate()
        with pytest.raises(RuntimeError, match="Distributed VAE tile decode failed"):
            vae.encode(image)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_mixed_tile_admission_across_ranks(tmp_path):
    torch.multiprocessing.spawn(_mixed_tile_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
