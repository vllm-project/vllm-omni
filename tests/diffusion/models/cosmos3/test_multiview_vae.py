# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Owner placement and failures, and the single-rank VAE path against the original serial code."""

import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.cosmos3.multiview_vae import stream_media_to_uint8_cthw
from vllm_omni.diffusion.models.cosmos3.transfer import media_to_uint8_cthw
from vllm_omni.diffusion.models.cosmos3.vae_owner import OwnerScheduler, VaeTask, _place
from vllm_omni.model_extras.cosmos3_lidar import load_lidar_frames

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

HEIGHT, WIDTH, NUM_FRAMES, LATENT_FRAMES = 32, 48, 9, 3


def _task(key: str, cost: float) -> VaeTask:
    return VaeTask(key, cost, (1,), torch.float32, run=lambda _: torch.zeros(1))


def test_place_longest_first_and_prefers_output_rank_on_ties() -> None:
    # 2 x 2 grid, grid rank = cfg_rank * 2 + sp_rank: hops to rank 0 are 0, 1, 1, 2.
    tasks = [_task("e", 1.0), _task("b", 3.0), _task("a", 5.0), _task("c", 3.0), _task("d", 2.0)]
    order, owners = _place(tasks, sp_size=2, cfg_size=2)
    assert [task.key for task in order] == ["a", "b", "c", "d", "e"]
    assert owners == {"a": 0, "b": 1, "c": 2, "d": 3, "e": 3}

    order, owners = _place([_task(str(i), 1.0) for i in range(6)], sp_size=4, cfg_size=1)
    assert owners == {"0": 0, "1": 1, "2": 2, "3": 3, "4": 0, "5": 1}


def _grid_rank0(monkeypatch, peer_message: str | None):
    """Grid rank 0 of an SP=2 grid whose collectives are recorded, and whose peer reports ``peer_message``."""
    from vllm_omni.diffusion.models.cosmos3 import vae_owner

    def all_gather_object(gathered, message, group):
        gathered[:] = [message, peer_message]

    monkeypatch.setattr(vae_owner.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(wait_stream=lambda stream: None))
    sp = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=None)
    cfg = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=None)
    scheduler = OwnerScheduler.__new__(OwnerScheduler)
    scheduler.__dict__.update(device=torch.device("cpu"), sp=sp, cfg=cfg, distributed=True, rank=0, stream=None)
    broadcasts = []
    monkeypatch.setattr(scheduler, "_broadcast", lambda tensor, owner: broadcasts.append(owner))
    return scheduler, broadcasts


def test_owner_failure_joins_every_collective_then_raises_everywhere(monkeypatch) -> None:
    scheduler, broadcasts = _grid_rank0(monkeypatch, peer_message=None)
    ran = []

    def missing():
        raise FileNotFoundError("control.mp4")

    def record_d(_unused: object) -> torch.Tensor:
        ran.append("d")
        return torch.zeros(1)

    # Owners on the 2-rank grid: a -> 0, b -> 1, c -> 1, d -> 0.
    tasks = [
        VaeTask("a", 5.0, (1,), torch.float32, run=lambda _: torch.zeros(1), prepare=missing),
        _task("b", 4.0),
        _task("c", 3.0),
        VaeTask("d", 1.0, (1,), torch.float32, run=record_d),
    ]
    with pytest.raises(RuntimeError, match="'a' failed on grid rank 0: FileNotFoundError") as raised:
        scheduler.run_on_all(tasks)
    assert broadcasts == [0, 1, 1, 0]
    assert ran == []
    assert isinstance(raised.value.__cause__, FileNotFoundError)


def test_peer_failure_raises_on_every_rank(monkeypatch) -> None:
    scheduler, broadcasts = _grid_rank0(monkeypatch, peer_message="VAE task 'b' failed on grid rank 1: OSError()")
    with pytest.raises(RuntimeError, match="'b' failed on grid rank 1"):
        scheduler.run_on_all([_task("a", 2.0), _task("b", 1.0)])
    assert broadcasts == [0, 1]


def _write_video(iio, path, seed: int, frames: int = 7) -> str:
    generator = np.random.default_rng(seed)
    video = [generator.integers(0, 256, (80, 128, 3), dtype=np.uint8) for _ in range(frames)]
    iio.imwrite(path, video, fps=10, codec="libx264")
    return str(path)


@pytest.mark.parametrize("max_frames", [None, 1, 5])
def test_stream_media_matches_media_to_uint8_cthw(tmp_path, max_frames) -> None:
    iio = pytest.importorskip("imageio.v3")
    path = _write_video(iio, tmp_path / "camera.mp4", seed=0, frames=9)

    expected = media_to_uint8_cthw(path, height=HEIGHT, width=WIDTH, max_frames=max_frames)
    actual = stream_media_to_uint8_cthw(path, height=HEIGHT, width=WIDTH, max_frames=max_frames)
    assert torch.equal(actual, expected)


class _LidarEncoder:
    config = {
        "fps": 10.0,
        "network_config": {"resolution": [128, 1800]},
        "spatial_compression": [16, 18],
        "latent_channels": 2,
        "streaming_chunk_frames": 2,
    }

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        latents = F.avg_pool3d(frames[:2].unsqueeze(0), (1, 16, 18))
        return latents.contiguous(memory_format=torch.channels_last_3d)


class _LidarDecoder:
    config = {
        "network_config": {"resolution": [128, 1800]},
        "range_projection": {"native_height": 4, "semantic_width": 5},
    }

    def __call__(self, latents: torch.Tensor) -> torch.Tensor:
        return F.interpolate(latents[:, :1].float(), size=(latents.shape[2], 4, 5)).expand(-1, 3, -1, -1, -1) * 3


def _single_rank_pipeline():
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.bfloat16
    pipeline.transformer = SimpleNamespace(latent_channel_size=3)
    pipeline.vae_scale_factor_temporal = 4
    pipeline.vae_scale_factor_spatial = 8
    pipeline.vae = SimpleNamespace(dtype=torch.bfloat16)
    pipeline._encode_video_tensor = lambda pixels: F.avg_pool3d(pixels[:, :, ::4].float(), (1, 8, 8))
    pipeline._decode_latents = lambda latents: (F.interpolate(latents.float(), size=(9, 32, 48)) * 2).bfloat16()
    pipeline.lidar_encoder = _LidarEncoder()
    pipeline.lidar_decoder = _LidarDecoder()
    return pipeline


def _encode_control_with_loader(monkeypatch, load_frames) -> None:
    from vllm_omni.diffusion.models.cosmos3 import multiview_vae

    monkeypatch.setattr(multiview_vae, "stream_media_to_uint8_cthw", load_frames)
    pipeline = _single_rank_pipeline()
    pipeline._encode_inputs(
        views=[{"camera_key": "camera_0", "control_path": "camera.mp4"}],
        height=HEIGHT,
        width=WIDTH,
        num_frames=NUM_FRAMES,
        frame_rate=30.0,
        vision_views=[],
        vision_frames=NUM_FRAMES,
        keep_first=False,
        require_complete=False,
        encode_control=True,
        lidar_request=None,
    )


def test_encode_disables_imageio_ffmpeg_sigint_prevention_before_threaded_load(monkeypatch) -> None:
    monkeypatch.delenv("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", raising=False)
    caller_thread = threading.current_thread()
    observed_settings: list[str | None] = []
    observed_threads: list[threading.Thread] = []

    def load_frames(*args, **kwargs):
        observed_settings.append(os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"))
        observed_threads.append(threading.current_thread())
        return torch.zeros((3, NUM_FRAMES, HEIGHT, WIDTH), dtype=torch.uint8)

    _encode_control_with_loader(monkeypatch, load_frames)

    assert observed_settings == ["1"]
    assert observed_threads[0] is not caller_thread
    assert observed_threads[0].name.startswith("cosmos3_vae_prepare")


def test_encode_preserves_explicit_imageio_ffmpeg_sigint_setting(monkeypatch) -> None:
    monkeypatch.setenv("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "0")

    def load_frames(*args, **kwargs):
        return torch.zeros((3, NUM_FRAMES, HEIGHT, WIDTH), dtype=torch.uint8)

    _encode_control_with_loader(monkeypatch, load_frames)

    assert os.environ["IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"] == "0"


def _original_encode(pipeline, views, field: str) -> torch.Tensor:
    """PR 6917's serial path: all views' pixels at once, then one encode per view."""
    pixels = pipeline._prepare_camera_major_pixels(
        views, field=field, height=HEIGHT, width=WIDTH, num_frames=NUM_FRAMES, keep_first=False
    )
    return torch.cat(
        [
            pipeline._encode_video_tensor(pixels[:, :, view * NUM_FRAMES : (view + 1) * NUM_FRAMES])
            for view in range(len(views))
        ],
        dim=2,
    )


def test_single_rank_encode_matches_original(tmp_path) -> None:
    iio = pytest.importorskip("imageio.v3")
    from safetensors.torch import save_file

    pipeline = _single_rank_pipeline()
    views = [
        {
            "camera_key": f"camera_{index}",
            "vision_path": _write_video(iio, tmp_path / f"vision_{index}.mp4", seed=index),
            "control_path": _write_video(iio, tmp_path / f"control_{index}.mp4", seed=10 + index),
        }
        for index in range(3)
    ]
    lidar_path = tmp_path / "lidar.safetensors"
    save_file({"frames": torch.rand(3, 4, 128, 1800)}, str(lidar_path))
    lidar_request = {"control_path": str(lidar_path), "condition_path": str(lidar_path)}

    vision, control, lidar_control, lidar_condition = pipeline._encode_inputs(
        views=views,
        height=HEIGHT,
        width=WIDTH,
        num_frames=NUM_FRAMES,
        frame_rate=30.0,
        vision_views=[0, 2],
        vision_frames=NUM_FRAMES,
        keep_first=False,
        require_complete=False,
        encode_control=True,
        lidar_request=lidar_request,
    )

    assert torch.equal(control, _original_encode(pipeline, views, "control"))
    expected_vision = _original_encode(pipeline, views, "vision")
    for view in (0, 2):
        span = slice(view * LATENT_FRAMES, (view + 1) * LATENT_FRAMES)
        assert torch.equal(vision[:, :, span], expected_vision[:, :, span])
    # The view without conditioned frames is not encoded.
    assert not vision[:, :, LATENT_FRAMES : 2 * LATENT_FRAMES].any()

    sweeps = 3  # 9 frames at 30 FPS, LiDAR at 10 FPS
    expected_lidar = pipeline.lidar_encoder(load_lidar_frames(lidar_path, num_sweeps=sweeps)).to(torch.bfloat16)
    assert torch.equal(lidar_control, expected_lidar)
    assert lidar_control.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(lidar_condition, pipeline._encode_lidar_condition(lidar_request, sweeps, lidar_control.shape))


def _vision_and_control_views(iio, tmp_path) -> list[dict[str, str]]:
    return [
        {
            "camera_key": f"camera_{index}",
            "vision_path": _write_video(iio, tmp_path / f"vision_{index}.mp4", seed=index, frames=NUM_FRAMES),
            "control_path": _write_video(iio, tmp_path / f"control_{index}.mp4", seed=10 + index, frames=NUM_FRAMES),
        }
        for index in range(2)
    ]


def _encode_vision_prefix(pipeline, views: list[dict[str, str]], vision_frames: int):
    return pipeline._encode_inputs(
        views=views,
        height=HEIGHT,
        width=WIDTH,
        num_frames=NUM_FRAMES,
        frame_rate=30.0,
        vision_views=[0, 1],
        vision_frames=vision_frames,
        keep_first=False,
        require_complete=False,
        encode_control=True,
        lidar_request=None,
    )


def _assert_vision_prefix(vision: torch.Tensor, expected: torch.Tensor, kept: int) -> None:
    assert vision.shape == expected.shape and vision.dtype == expected.dtype
    for view in range(2):
        start = view * LATENT_FRAMES
        assert torch.equal(vision[:, :, start : start + kept], expected[:, :, start : start + kept])
        assert not vision[:, :, start + kept : start + LATENT_FRAMES].any()


@pytest.mark.parametrize("vision_frames", [1, 5, NUM_FRAMES])
def test_single_rank_encode_truncates_vision_to_conditioned_frames(tmp_path, monkeypatch, vision_frames: int) -> None:
    """Only the leading ``vision_frames`` are loaded and encoded; later latent frames are zero."""
    iio = pytest.importorskip("imageio.v3")
    from vllm_omni.diffusion.models.cosmos3 import multiview_vae

    loaded: dict[str, int | None] = {}
    load_frames = multiview_vae.stream_media_to_uint8_cthw

    def record_load(value: str, *, height: int, width: int, max_frames: int | None = None) -> torch.Tensor:
        loaded[os.path.basename(value)] = max_frames
        return load_frames(value, height=height, width=width, max_frames=max_frames)

    monkeypatch.setattr(multiview_vae, "stream_media_to_uint8_cthw", record_load)
    pipeline = _single_rank_pipeline()
    encode = pipeline._encode_video_tensor
    encoded_frames: list[int] = []

    def record_encode(pixels: torch.Tensor) -> torch.Tensor:
        encoded_frames.append(pixels.shape[2])
        return encode(pixels)

    pipeline._encode_video_tensor = record_encode
    views = _vision_and_control_views(iio, tmp_path)

    vision, control, _, _ = _encode_vision_prefix(pipeline, views, vision_frames)

    assert sorted(encoded_frames) == sorted([vision_frames, vision_frames, NUM_FRAMES, NUM_FRAMES])
    assert loaded == {
        "vision_0.mp4": vision_frames,
        "vision_1.mp4": vision_frames,
        "control_0.mp4": NUM_FRAMES,
        "control_1.mp4": NUM_FRAMES,
    }
    kept = (vision_frames - 1) // 4 + 1
    expected_vision = _original_encode(pipeline, views, "vision")
    _assert_vision_prefix(vision, expected_vision, kept)
    assert torch.equal(control, _original_encode(pipeline, views, "control"))


def test_grid_ranks_allocate_and_place_truncated_vision(tmp_path, monkeypatch) -> None:
    """A rank that does not own a vision task receives it in the shortened shape and places it per camera."""
    iio = pytest.importorskip("imageio.v3")
    vision_frames, kept = 5, 2
    views = _vision_and_control_views(iio, tmp_path)
    sent: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    received: dict[int, list[tuple[int, ...]]] = {0: [], 1: []}
    owners: dict[int, list[int]] = {0: [], 1: []}
    latents = {}
    for rank in (0, 1):
        scheduler, _ = _grid_rank0(monkeypatch, peer_message=None)
        scheduler.rank = rank
        arrivals = iter(sent[0])

        def broadcast(tensor: torch.Tensor, owner: int, rank: int = rank, arrivals=arrivals) -> None:
            owners[rank].append(owner)
            if owner == rank:
                sent[rank].append(tensor.clone())
                return
            received[rank].append(tuple(tensor.shape))
            if rank == 1:
                tensor.copy_(next(arrivals))

        monkeypatch.setattr(scheduler, "_broadcast", broadcast)
        pipeline = _single_rank_pipeline()
        pipeline._vae_scheduler = scheduler
        latents[rank] = _encode_vision_prefix(pipeline, views, vision_frames)

    control_shape = (1, 3, LATENT_FRAMES, HEIGHT // 8, WIDTH // 8)
    vision_shape = (1, 3, kept, HEIGHT // 8, WIDTH // 8)
    assert owners == {0: [0, 1, 0, 1], 1: [0, 1, 0, 1]}
    assert received == {0: [control_shape, vision_shape], 1: [control_shape, vision_shape]}
    assert [tuple(tensor.shape) for tensor in sent[0]] == [control_shape, vision_shape]

    vision, control, _, _ = latents[1]
    expected_vision = _original_encode(pipeline, views, "vision")
    expected_control = _original_encode(pipeline, views, "control")
    _assert_vision_prefix(vision, expected_vision, kept)
    assert torch.equal(control, expected_control)
    own = slice(0, LATENT_FRAMES)
    assert torch.equal(latents[0][0][:, :, :kept], expected_vision[:, :, :kept])
    assert torch.equal(latents[0][1][:, :, own], expected_control[:, :, own])


def test_single_rank_encode_rejects_lidar_condition_without_generated_sweeps() -> None:
    pipeline = _single_rank_pipeline()
    lidar_request = {"control_path": "unused.safetensors", "condition_path": "unused.safetensors"}
    with pytest.raises(ValueError, match="must leave at least one"):
        pipeline._encode_inputs(
            views=[],
            height=HEIGHT,
            width=WIDTH,
            num_frames=NUM_FRAMES,
            frame_rate=30.0,
            vision_views=[],
            vision_frames=NUM_FRAMES,
            keep_first=False,
            require_complete=False,
            encode_control=False,
            lidar_request={**lidar_request, "num_conditional_sweeps": 3},
        )


def test_single_rank_decode_matches_original() -> None:
    pipeline = _single_rank_pipeline()
    generator = torch.Generator().manual_seed(0)
    camera = torch.randn(1, 3, 2 * LATENT_FRAMES, 4, 6, generator=generator)
    lidar_latents = torch.randn(1, 2, 3, 8, 100, generator=generator)

    video, lidar = pipeline._decode_outputs(
        [camera, lidar_latents], num_views=2, num_frames=NUM_FRAMES, height=HEIGHT, width=WIDTH, return_lidar=True
    )

    # PR 6917's serial path: one decode per view, copied to the host, then clamped.
    expected = torch.cat(
        [pipeline._decode_latents(camera.narrow(2, view * LATENT_FRAMES, LATENT_FRAMES)) for view in range(2)], dim=2
    ).clamp_(-1, 1)
    assert video.device.type == "cpu" and video.dtype == torch.bfloat16
    assert torch.equal(video, expected)
    assert lidar.device.type == "cpu" and lidar.dtype == torch.float32
    assert torch.equal(lidar, pipeline.lidar_decoder(lidar_latents))

    video, lidar = pipeline._decode_outputs(
        [camera], num_views=2, num_frames=NUM_FRAMES, height=HEIGHT, width=WIDTH, return_lidar=False
    )
    assert torch.equal(video, expected) and lidar is None
