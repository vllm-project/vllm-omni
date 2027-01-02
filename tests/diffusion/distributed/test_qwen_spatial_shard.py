# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import signal
import threading
import weakref
from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers.models.autoencoders import AutoencoderKLQwenImage

from vllm_omni.diffusion import registry
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders import qwen_spatial_shard, wan_spatial_shard
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_qwenimage import DistributedAutoencoderKLQwenImage
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeExecutor
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    REPORT_ATTR,
    WanVaeFastPathReport,
    install_wan_vae_fastpath,
)
from vllm_omni.diffusion.executor import multiproc_executor
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor, _ExecutorShutdownCleaner
from vllm_omni.diffusion.models.anima.pipeline_anima import AnimaPipeline
from vllm_omni.diffusion.models.krea2.pipeline_krea2 import Krea2Pipeline
from vllm_omni.diffusion.models.ming_image.pipeline import MingImageDiffusionPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _model(cls=DistributedAutoencoderKLQwenImage, channels=4, full_topology=False):
    return cls(
        base_dim=4,
        z_dim=2,
        dim_mult=[1, 2, 4, 4] if full_topology else [1, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True] if full_topology else [True],
        input_channels=channels,
        latents_mean=[0, 0],
        latents_std=[1, 1],
    ).eval()


def _executor(mode, size=2, group=None):
    def no_tiles(*args, **kwargs):
        raise AssertionError("spatial decode must not use tile executor")

    executor = DistributedVaeExecutor.__new__(DistributedVaeExecutor)
    executor.group = group
    executor._error_group = group
    executor._error_status = torch.zeros((), dtype=torch.int32)
    executor.set_parallel_size(size, mode)
    executor.execute = no_tiles
    return executor


@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width"])
def test_uninitialized_spatial_decode_rejected(mode):
    vae = _model()
    vae.distributed_executor = _executor(mode)
    with pytest.raises(RuntimeError, match="initialized"):
        vae.decode(torch.randn(2, 2, 1, 3, 3))


@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width"])
@pytest.mark.parametrize("dp_size", [1, 2], ids=["shared-request", "rank-local-requests"])
def test_registry_qwen_spatial_shard_requires_shared_request(monkeypatch, mode, dp_size):
    class Pipeline(torch.nn.Module):
        def __init__(self, od_config):
            super().__init__()
            self.vae = _model()
            self.vae.distributed_executor = _executor("tile", size=1)

    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda _: Pipeline)
    config = OmniDiffusionConfig(
        model_class_name="test_qwen_vae",
        parallel_config=DiffusionParallelConfig(
            data_parallel_size=dp_size,
            ulysses_degree=2 if dp_size == 1 else 1,
            vae_patch_parallel_size=2,
            vae_parallel_mode=mode,
        ),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
    )
    if dp_size == 2:
        with pytest.raises(ValueError, match="rank-local DP"):
            registry.initialize_model(config)
    else:
        executor = registry.initialize_model(config).vae.distributed_executor
        assert (executor.parallel_size, executor.parallel_mode) == (2, mode)


def test_patch_modules_reuses_loaded_convolution_parameters():
    decoder = _model().decoder
    parameters = dict(decoder.named_parameters())
    rng_state = torch.get_rng_state()
    qwen_spatial_shard._patch_modules(decoder, None, "height")
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert parameters.keys() == dict(decoder.named_parameters()).keys()
    for name, param in decoder.named_parameters():
        assert param is parameters[name]


def test_spatial_shard_and_decoder_fastpath_are_mutually_exclusive(monkeypatch):
    monkeypatch.setattr(qwen_spatial_shard, "_rank_world", lambda group: (0, 2))
    vae = _model()
    setattr(vae, REPORT_ATTR, WanVaeFastPathReport(level="lossless", installed=True, family="qwen_image"))
    with pytest.raises(ValueError, match="fast path"):
        qwen_spatial_shard.install_qwen_spatial_shard_decode(vae, object(), "height")

    sharded_vae = _model()
    sharded_vae._qwen_spatial_shard_config = (object(), "height", 2)
    report = install_wan_vae_fastpath(sharded_vae, level="lossless")
    assert not report.installed
    assert report.reason == "spatial-shard decode is already installed on this VAE"


def _worker(rank, path, direction):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        cases = [(3, 2, 4, 1, False), (4, 7, 3, 1, False), (4, 2, 3, 3, False), (4, 2, 1, 1, False), (4, 2, 3, 3, True)]
        for channels, batch, extent, frames, full_topology in cases:
            torch.manual_seed(42)
            reference = _model(AutoencoderKLQwenImage, channels, full_topology)
            vae = _model(channels=channels, full_topology=full_topology)
            vae.load_state_dict(reference.state_dict())
            vae.requires_grad_(False)
            vae.distributed_executor = _executor(f"spatial_shard_{direction}", group=dist.group.WORLD)
            vae.enable_tiling()
            shape = (batch, 2, frames, extent, 3) if direction == "height" else (batch, 2, frames, 3, extent)
            z = torch.randn(shape)
            before = {key: value.clone() for key, value in vae.state_dict().items()}
            with torch.no_grad():
                expected = reference.decode(z).sample
                actual = vae.decode(z).sample
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                assert vae.state_dict().keys() == before.keys()
                for key, value in vae.state_dict().items():
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)
                assert not any(p.requires_grad for p in vae.parameters())
                assert not any(m.training for m in vae.modules())
                assert all(v is None for v in vae._feat_map)
                torch.testing.assert_close(vae.tiled_decode(z, return_dict=False)[0], expected, rtol=1e-4, atol=1e-5)
                vae.enable_slicing()
                torch.testing.assert_close(vae.decode(z, return_dict=False)[0], expected, rtol=1e-4, atol=1e-5)
                vae.disable_slicing()
                vae.disable_tiling()
                image = torch.randn(batch, channels, 1, 8, 8)
                reference.encode(image)
                vae.encode(image)
                torch.testing.assert_close(vae.decode(z).sample, expected, rtol=1e-4, atol=1e-5)
        for bad_mode in ["tile", "spatial_shard_width" if direction == "height" else "spatial_shard_height"]:
            vae.distributed_executor.parallel_mode = bad_mode
            for decode in (vae.decode, vae.tiled_decode):
                with pytest.raises(ValueError, match="fresh VAE"):
                    decode(z)
        vae.distributed_executor.parallel_mode = f"spatial_shard_{direction}"
        vae.distributed_executor.group = object()
        with pytest.raises(ValueError, match="fresh VAE"):
            vae.decode(z)
        vae.distributed_executor.group = dist.group.WORLD
        vae.distributed_executor.parallel_size = 1
        with pytest.raises(ValueError, match="parallel"):
            vae.decode(z)
        vae = _model()
        vae.distributed_executor = _executor(f"spatial_shard_{direction}", size=3, group=dist.group.WORLD)
        with pytest.raises(ValueError, match="parallel"):
            vae.decode(z)
        assert not getattr(vae, "_qwen_spatial_shard_config", None)
        vae.distributed_executor = _executor(f"spatial_shard_{direction}")
        with pytest.raises(ValueError, match="process group"):
            vae.decode(z)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("direction", ["height", "width"])
def test_real_qwen_distributed_decode(tmp_path, direction):
    mp.start_processes(_worker, args=(str(tmp_path / "gloo"), direction), nprocs=2, join=True, start_method="spawn")


def _preparation_failure_worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        vae = _model()
        vae.distributed_executor = _executor("spatial_shard_height", group=dist.group.WORLD)
        vae.distributed_executor._error_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))

        def fail_preparation(module, args):
            if rank == 1:
                raise torch.OutOfMemoryError("injected preparation OOM")

        def forbid_decoder(module, args):
            raise AssertionError("decoder entered after another rank failed preparation")

        preparation_hook = vae.post_quant_conv.register_forward_pre_hook(fail_preparation)
        decoder_hook = vae.decoder.register_forward_pre_hook(forbid_decoder)
        try:
            with pytest.raises(torch.OutOfMemoryError, match="spatial decode preparation"):
                vae.decode(torch.randn(2, 2, 1, 3, 3))
        finally:
            preparation_hook.remove()
        try:
            with pytest.raises(RuntimeError, match="5D latent"):
                vae.decode(torch.randn(2, 1, 3, 3))
        finally:
            decoder_hook.remove()
        assert all(value is None for value in vae._feat_map)
        with torch.no_grad():
            assert vae.decode(torch.randn(2, 2, 1, 3, 3)).sample.shape == (2, 4, 1, 6, 6)
    finally:
        dist.destroy_process_group()


def test_spatial_preparation_oom_propagates_to_all_ranks(tmp_path):
    mp.start_processes(
        _preparation_failure_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True, start_method="spawn"
    )


class _FailRescaleFactor:
    def __init__(self, value: float, fail: bool):
        self._value = value
        self._fail = fail

    def __rtruediv__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._fail:
            raise torch.OutOfMemoryError("injected Ming pre-VAE rescale OOM")
        return tensor / self._value


def _ming_pre_vae_preparation_failure_worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        error_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))
        for direction in ("height", "width"):
            torch.manual_seed(17)
            reference = _model(AutoencoderKLQwenImage)
            vae = _model()
            vae.load_state_dict(reference.state_dict())
            vae.requires_grad_(False)
            vae.register_to_config(scaling_factor=0.5, shift_factor=0.1)
            vae.distributed_executor = _executor(f"spatial_shard_{direction}", group=dist.group.WORLD)
            vae.distributed_executor._error_group = error_group

            pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
            torch.nn.Module.__init__(pipeline)
            pipeline.vae = vae

            latents = torch.randn(1, 2, 2, 3, 3)
            with torch.no_grad():
                flat_ref = pipeline._flatten_latent_frames(latents).to(reference.dtype).unsqueeze(2)
                expected = reference.decode((flat_ref / 0.5) + 0.1, return_dict=False)[0].squeeze(2)

            def forbid_decode(*args, **kwargs):
                raise AssertionError("vae.decode entered after another rank failed pre-VAE preparation")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(vae, "decode", forbid_decode)
                patch.setattr(vae.config, "scaling_factor", _FailRescaleFactor(0.5, fail=(rank == 1)))
                with pytest.raises(torch.OutOfMemoryError, match="Ming-Image latent preparation"):
                    pipeline._decode_latent_frames(latents)
            assert getattr(vae, "_qwen_spatial_shard_config", None) is None

            with torch.no_grad():
                torch.testing.assert_close(pipeline._decode_latent_frames(latents), expected, rtol=1e-4, atol=1e-5)
            assert getattr(vae, "_qwen_spatial_shard_config", None) is not None

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(vae, "decode", forbid_decode)
                patch.setattr(vae.config, "scaling_factor", _FailRescaleFactor(0.5, fail=(rank == 1)))
                with pytest.raises(torch.OutOfMemoryError, match="Ming-Image latent preparation"):
                    pipeline._decode_latent_frames(latents)

            original_flatten = pipeline._flatten_latent_frames

            def fail_flatten(tensor):
                if rank == 1:
                    raise ValueError("injected Ming pre-VAE flatten failure")
                return original_flatten(tensor)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(vae, "decode", forbid_decode)
                patch.setattr(pipeline, "_flatten_latent_frames", fail_flatten)
                with pytest.raises(RuntimeError, match="Ming-Image latent preparation"):
                    pipeline._decode_latent_frames(latents)

            with torch.no_grad():
                torch.testing.assert_close(pipeline._decode_latent_frames(latents), expected, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_ming_pre_vae_preparation_failure_propagates_and_recovers(tmp_path):
    mp.start_processes(
        _ming_pre_vae_preparation_failure_worker,
        args=(str(tmp_path / "gloo"),),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


def _sibling_pre_vae_preparation_failure_worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        error_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))

        def forbid_decode(*args, **kwargs):
            raise AssertionError("vae.decode entered after another rank failed pre-VAE preparation")

        for direction in ("height", "width"):
            torch.manual_seed(23)
            reference = _model(AutoencoderKLQwenImage)
            vae = _model()
            vae.load_state_dict(reference.state_dict())
            vae.requires_grad_(False)
            vae.distributed_executor = _executor(f"spatial_shard_{direction}", group=dist.group.WORLD)
            vae.distributed_executor._error_group = error_group

            qwen = QwenImagePipeline.__new__(QwenImagePipeline)
            torch.nn.Module.__init__(qwen)
            qwen.vae = vae
            qwen.vae_scale_factor = 2
            packed = torch.randn(1, 4, 8)
            unpacked = QwenImagePipeline._unpack_latents(packed, 8, 8, 2)
            with torch.no_grad():
                expected = reference.decode(unpacked.to(reference.dtype), return_dict=False)[0][:, :, 0]

            def fail_qwen_unpack(latents, height, width, scale):
                if rank == 1:
                    raise torch.OutOfMemoryError("injected Qwen-Image pre-VAE unpack OOM")
                return QwenImagePipeline._unpack_latents(latents, height, width, scale)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(vae, "decode", forbid_decode)
                patch.setattr(qwen, "_unpack_latents", fail_qwen_unpack)
                with pytest.raises(torch.OutOfMemoryError, match="Qwen-Image latent preparation"):
                    qwen._decode_latents(packed, 8, 8)
            assert getattr(vae, "_qwen_spatial_shard_config", None) is None

            with torch.no_grad():
                torch.testing.assert_close(qwen._decode_latents(packed, 8, 8).output, expected, rtol=1e-4, atol=1e-5)
            assert getattr(vae, "_qwen_spatial_shard_config", None) is not None

            def fail_qwen_post_install(latents, height, width, scale):
                if rank == 1:
                    raise ValueError("injected Qwen-Image post-install preparation error")
                return QwenImagePipeline._unpack_latents(latents, height, width, scale)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(vae, "decode", forbid_decode)
                patch.setattr(qwen, "_unpack_latents", fail_qwen_post_install)
                with pytest.raises(RuntimeError, match="Qwen-Image latent preparation"):
                    qwen._decode_latents(packed, 8, 8)

            with torch.no_grad():
                torch.testing.assert_close(qwen._decode_latents(packed, 8, 8).output, expected, rtol=1e-4, atol=1e-5)

        for name, expected_stage in (("krea2", "Krea2 latent preparation"), ("anima", "Anima latent preparation")):
            torch.manual_seed(29)
            reference = _model(AutoencoderKLQwenImage)
            vae = _model()
            vae.load_state_dict(reference.state_dict())
            vae.requires_grad_(False)
            vae.distributed_executor = _executor("spatial_shard_height", group=dist.group.WORLD)
            vae.distributed_executor._error_group = error_group

            if name == "krea2":
                pipeline = Krea2Pipeline.__new__(Krea2Pipeline)
                torch.nn.Module.__init__(pipeline)
                pipeline.vae = vae
                pipeline.vae_scale_factor = 2
                pipeline.patch_size = 2
                packed = torch.randn(1, 4, 8)
                unpacked = pipeline._unpack_latents(packed, 8, 8)
                with torch.no_grad():
                    expected = reference.decode(unpacked.to(reference.dtype), return_dict=False)[0][:, :, 0]
                original_unpack = pipeline._unpack_latents

                def fail_krea2_unpack(latents, height, width, _orig=original_unpack):
                    if rank == 1:
                        raise torch.OutOfMemoryError("injected Krea2 pre-VAE OOM")
                    return _orig(latents, height, width)

                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(vae, "decode", forbid_decode)
                    patch.setattr(pipeline, "_unpack_latents", fail_krea2_unpack)
                    with pytest.raises(torch.OutOfMemoryError, match=expected_stage):
                        pipeline._decode_latents(packed, 8, 8)
                assert getattr(vae, "_qwen_spatial_shard_config", None) is None
                with torch.no_grad():
                    torch.testing.assert_close(pipeline._decode_latents(packed, 8, 8), expected, rtol=1e-4, atol=1e-5)
            else:
                pipeline = AnimaPipeline.__new__(AnimaPipeline)
                torch.nn.Module.__init__(pipeline)
                pipeline.vae = vae
                latents_5d = torch.randn(1, 2, 1, 4, 4)
                with torch.no_grad():
                    expected = reference.decode(latents_5d.to(reference.dtype), return_dict=False)[0][:, :, 0]
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(vae, "decode", forbid_decode)
                    if rank == 1:
                        patch.setattr(vae.config, "latents_mean", [0.0])
                    with pytest.raises(RuntimeError, match=expected_stage):
                        pipeline.decode_latents(latents_5d)
                assert getattr(vae, "_qwen_spatial_shard_config", None) is None
                with torch.no_grad():
                    torch.testing.assert_close(
                        pipeline.decode_latents(latents_5d).output, expected, rtol=1e-4, atol=1e-5
                    )
    finally:
        dist.destroy_process_group()


def test_sibling_pre_vae_preparation_failure_propagates_and_recovers(tmp_path):
    mp.start_processes(
        _sibling_pre_vae_preparation_failure_worker,
        args=(str(tmp_path / "gloo"),),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


def _spatial_failure_worker(rank, path, ready, start, failure_stage, injected, peer_blocked):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{path}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    vae = _model()
    vae.distributed_executor = _executor("spatial_shard_height", group=dist.group.WORLD)
    if failure_stage == "halo":
        with torch.no_grad():
            vae.decode(torch.randn(1, 2, 1, 3, 3))

    original_ensure_recv_buf = wan_spatial_shard._ensure_recv_buf

    def fail_allocation(buf, reference, **kwargs):
        if buf is None or buf.shape != reference.shape:
            if rank == 0:
                peer_blocked.set()
                threading.Event().wait(60)
                raise AssertionError("blocked halo peer survived shutdown")
            assert peer_blocked.wait(10), "rank 0 did not enter halo allocation"
            injected.set()
            raise torch.OutOfMemoryError("injected halo allocation OOM")
        return original_ensure_recv_buf(buf, reference, **kwargs)

    original_patch_modules = qwen_spatial_shard._patch_modules

    def fail_installation(module, group, split_dim):
        original_patch_modules(module, group, split_dim)
        if rank == 1 and any(
            isinstance(child, wan_spatial_shard.WanDistConv2d) and any(child._non_split_padding)
            for child in module.children()
        ):
            assert not getattr(vae, "_qwen_spatial_shard_config", None)
            injected.set()
            raise torch.OutOfMemoryError("injected partial installation OOM")

    class DecodeWorker:
        def execute_method(self, method, *args, **kwargs):
            with torch.no_grad():
                return vae.decode(torch.randn(1, 2, 1, 5, 5))

    try:
        with pytest.MonkeyPatch.context() as patch:
            if failure_stage == "install":
                patch.setattr(qwen_spatial_shard, "_patch_modules", fail_installation)
            else:
                patch.setattr(wan_spatial_shard, "_ensure_recv_buf", fail_allocation)
            ready[rank].set()
            assert start.wait(60)
            proc = WorkerProc.__new__(WorkerProc)
            proc.worker = DecodeWorker()
            proc.gpu_id = rank
            proc.od_config = SimpleNamespace(step_execution=True)
            proc.result_mq = object()
            proc._running = True
            proc._return_result = lambda *args, **kwargs: None
            message: dict[str, object] | None = {
                "type": "rpc",
                "method": "execute_model",
                "output_rank": 0,
                "exec_all_ranks": True,
            }

            def recv_message():
                nonlocal message
                if message is not None:
                    result, message = message, None
                    return result
                threading.Event().wait(60)
                raise AssertionError("worker continued after spatial decode failure")

            proc.recv_message = recv_message
            proc._worker_busy_loop()
    except BaseException as error:
        raise SystemExit(2) from error


@pytest.mark.parametrize("failure_stage", ["halo", "install"])
def test_spatial_oom_closes_worker_group(tmp_path, failure_stage, monkeypatch):
    if failure_stage == "halo":
        monkeypatch.setattr(multiproc_executor, "_WORKER_SHUTDOWN_GRACE_S", 0.25)
        monkeypatch.setattr(multiproc_executor, "_EXTENDED_WORKER_SHUTDOWN_GRACE_S", 0.25)
        monkeypatch.setattr(multiproc_executor, "_WORKER_TERMINATE_GRACE_S", 1.0)
        monkeypatch.setattr(multiproc_executor, "_WORKER_KILL_GRACE_S", 1.0)
    ctx = mp.get_context("spawn")
    ready = [ctx.Event(), ctx.Event()]
    start = ctx.Event()
    injected = ctx.Event()
    peer_blocked = ctx.Event()
    processes = [
        ctx.Process(
            target=_spatial_failure_worker,
            args=(rank, str(tmp_path / "gloo"), ready, start, failure_stage, injected, peer_blocked),
        )
        for rank in range(2)
    ]
    executor = MultiprocDiffusionExecutor.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._is_failed = False
    executor._processes = processes
    executor._failure_callbacks = []
    executor._pump_stop = threading.Event()
    executor._futures_lock = threading.RLock()
    pending_request: Future[object] = Future()
    executor._rpc_futures = {0: pending_request}
    executor._output_futures = {}
    executor._batch_split_map = {}
    executor._completed_outputs = {}
    executor._dropped_output_ids = {}
    executor._shutdown_cleaner = _ExecutorShutdownCleaner(processes=processes)
    executor._finalizer = weakref.finalize(executor, executor._shutdown_cleaner)
    failed = threading.Event()
    executor.register_failure_callback(failed.set)
    try:
        for process in processes:
            process.start()
        assert all(event.wait(60) for event in ready), "workers did not become ready"
        executor._start_worker_monitor()
        start.set()
        assert failed.wait(15), "worker group survived a spatial decode failure"
        assert injected.is_set(), "failure did not reach the intended injection point"
        assert executor.is_dead
        assert all(not process.is_alive() for process in processes)
        assert processes[1].exitcode == 1
        if failure_stage == "halo":
            assert peer_blocked.is_set()
            assert processes[0].exitcode == -signal.SIGTERM
        else:
            assert processes[0].exitcode == 1
        with pytest.raises(RuntimeError, match="shut down"):
            pending_request.result(timeout=1)
        with pytest.raises(RuntimeError, match="closed"):
            executor.collective_rpc("execute_model")
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
        for process in processes:
            if process.pid is not None:
                process.join(5)
        executor.shutdown()


@pytest.mark.parametrize("mode", ["spatial_shard_height", "spatial_shard_width"])
def test_single_rank_full_decode_ignores_tile_threshold(mode):
    torch.set_num_threads(1)
    torch.manual_seed(3)
    vae = _model()
    reference = _model(AutoencoderKLQwenImage)
    reference.load_state_dict(vae.state_dict())
    vae.distributed_executor = _executor(mode, size=1)
    vae.enable_tiling(tile_sample_min_height=2, tile_sample_min_width=2)
    z = torch.randn(2, 2, 2, 3, 3)
    with torch.no_grad():
        expected = reference.decode(z).sample
        torch.testing.assert_close(vae.decode(z).sample, expected)
        torch.testing.assert_close(vae.tiled_decode(z, return_dict=False)[0], expected)
    assert not getattr(vae, "_qwen_spatial_shard_config", None)


def test_cache_cleared_on_decoder_exception():
    vae = _model()
    vae.distributed_executor = _executor("spatial_shard_height", size=1)

    def fail(module, args):
        vae._feat_map[0] = args[0].clone()
        raise RuntimeError("decoder failed")

    handle = vae.decoder.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="decoder failed"):
            vae.decode(torch.randn(2, 2, 1, 3, 3))
    finally:
        handle.remove()
    assert all(v is None for v in vae._feat_map)
    assert vae._conv_idx == [0]
