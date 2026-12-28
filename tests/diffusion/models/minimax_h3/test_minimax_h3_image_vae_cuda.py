# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA paths of the MiniMax-H3-Image VAE: the encoder and the CUDA-graph tile decode.

The encoder tests run the paths of a CUDA host: by default every reference tile
is encoded alone through 2-D single-frame convolutions; ``conv2d_batched`` encodes
the tiles in batches and ``conv3d`` is the released path, both through
``minimax_h3_image_vae_encoder``. The CPU tests in ``test_minimax_h3_image.py``
exercise the same paths for every platform default.
"""

import gc
import weakref

import pytest
import torch
from PIL import Image

from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _tiny_vae_config
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE, _split_tiles
from vllm_omni.platforms.interface import pause_gc_during_capture

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _cleanup_cuda_graphs():
    yield
    if torch.cuda.is_available():
        torch.accelerator.synchronize()
    gc.collect()


@pytest.fixture
def release_vae(request: pytest.FixtureRequest):
    def _track(vae: MiniMaxH3ImageVAE) -> MiniMaxH3ImageVAE:
        request.addfinalizer(vae.release_cuda_graphs)
        return vae

    return _track


def _small_vae_config() -> dict[str, object]:
    return {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 64,
        "vae_tile_overlap_min": 16,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {"dim_head": 64, "heads": 4, "num_layers": 2, "rope_dim_ratio": 0.5, "rope_theta": 100.0},
    }


def _make_small_vae() -> MiniMaxH3ImageVAE:
    torch.manual_seed(0)
    vae = MiniMaxH3ImageVAE(_small_vae_config()).cuda().eval()
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    return vae


def _vae_and_image():
    with torch.device("cuda"):
        vae = image_vae.MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    pixels = (torch.rand(96, 128, 3) * 255).to(torch.uint8).numpy()
    return vae, Image.fromarray(pixels)


def _tile_count(vae, height, width):
    rows = len(image_vae._split_tiles(height, vae.tile_size, vae.tile_overlap_min)[0])
    columns = len(image_vae._split_tiles(width, vae.tile_size, vae.tile_overlap_min)[0])
    return rows * columns


def _convolutions(vae):
    return sum(isinstance(module, image_vae._CausalConv3d) for module in vae.encoder.modules())


def _encode(vae, image):
    return vae.encode_image_latent(image, generator=torch.Generator().manual_seed(0))


def test_cuda_encodes_one_2d_tile_per_forward_by_default(monkeypatch):
    vae, image = _vae_and_image()
    tiles = _tile_count(vae, *image.size)
    assert vae.encoder_mode == "conv2d" and vae._tile_encoder() == vae._encode_moments
    forwards = []
    handle = vae.encoder.register_forward_pre_hook(lambda module, args: forwards.append(tuple(args[0].shape)))
    calls = []
    original = image_vae._CausalConv3d._forward_single_frame

    def recording(self, value):
        calls.append(1)
        return original(self, value)

    monkeypatch.setattr(image_vae._CausalConv3d, "_forward_single_frame", recording)

    _encode(vae, image)

    handle.remove()
    assert forwards == [(1, 3, 1, vae.tile_size, vae.tile_size)] * tiles
    assert len(calls) == tiles * _convolutions(vae)


def test_cuda_batches_the_tiles_in_2d_forwards_on_request(monkeypatch):
    vae, image = _vae_and_image()
    tiles = _tile_count(vae, *image.size)
    batch = image_vae._ENCODER_TILE_BATCH
    assert tiles == 35 and tiles > 2 * batch
    vae.encoder_mode = "conv2d_batched"
    assert isinstance(vae._tile_encoder(), image_vae._BatchedEncoder)
    forwards = []
    handle = vae.encoder.register_forward_pre_hook(lambda module, args: forwards.append(tuple(args[0].shape)))
    calls = []
    original = image_vae._CausalConv3d._forward_single_frame

    def recording(self, value):
        calls.append(1)
        return original(self, value)

    monkeypatch.setattr(image_vae._CausalConv3d, "_forward_single_frame", recording)

    _encode(vae, image)

    handle.remove()
    tile_shape = (vae.tile_size, vae.tile_size)
    assert forwards == [(batch, 3, 1, *tile_shape), (batch, 3, 1, *tile_shape), (tiles % batch, 3, 1, *tile_shape)]
    assert len(calls) == -(-tiles // batch) * _convolutions(vae)


def test_cuda_conv3d_mode_runs_the_released_path(monkeypatch):
    vae, image = _vae_and_image()
    tiles = _tile_count(vae, *image.size)
    vae.encoder_mode = "conv3d"
    assert vae._tile_encoder() == vae._encode_moments
    forwards = []
    handle = vae.encoder.register_forward_pre_hook(lambda module, args: forwards.append(tuple(args[0].shape)))
    calls = []
    original = image_vae._CausalConv3d._forward_single_frame

    def recording(self, value):
        calls.append(1)
        return original(self, value)

    monkeypatch.setattr(image_vae._CausalConv3d, "_forward_single_frame", recording)

    _encode(vae, image)

    handle.remove()
    assert forwards == [(1, 3, 1, vae.tile_size, vae.tile_size)] * tiles
    assert calls == []


def test_cuda_encoder_matches_the_released_path_without_tf32(monkeypatch):
    vae, image = _vae_and_image()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    vae.encoder_mode = "conv3d"
    released = _encode(vae, image)

    for mode in ("conv2d", "conv2d_batched"):
        vae.encoder_mode = mode
        torch.testing.assert_close(_encode(vae, image), released, rtol=1e-3, atol=1e-5)


def test_cuda_default_encoder_keeps_the_released_latents_within_convolution_rounding():
    vae, image = _vae_and_image()
    default = _encode(vae, image)
    vae.encoder_mode = "conv3d"
    released = _encode(vae, image)

    difference = (default - released).pow(2).mean().sqrt()
    assert float(difference / released.pow(2).mean().sqrt()) < 1e-2


def test_graph_tile_decode_is_bitwise_eager(release_vae):
    vae = release_vae(_make_small_vae())
    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")
    eager = vae.decode_latent(latent)
    graphed = vae.decode_latent(latent, use_cuda_graph=True)
    again = vae.decode_latent(latent, use_cuda_graph=True)
    assert torch.equal(eager, graphed)
    assert torch.equal(graphed, again)
    # One tile shape, replayed over parallel stream replicas (one on ROCm).
    assert len(vae._decode_graphs.entries) == 1
    replicas = len(next(iter(vae._decode_graphs.entries.values())))
    assert replicas == 1 if torch.version.hip else replicas > 1


def test_concurrent_graph_replicas_match_eager_at_release_width(release_vae):
    """Parallel replica replay must not share a capture stream's cuBLAS workspace.

    The toy decoder above is too small to exercise the workspace; at the release
    decoder width, replicas captured on one shared side stream race when map()
    replays them concurrently and return corrupted tiles.
    """
    if torch.version.hip:
        pytest.skip("ROCm replays one graph replica")
    config = {
        "_class_name": "MiniMaxH3ImageVAE",
        "latent_channels": 24,
        "latents_mean": [0.1] * 24,
        "latents_std": [2.0] * 24,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
        "vit_decoder_2d": True,
        "vit_decoder_kwargs": {
            "dim_head": 64,
            "heads": 16,
            "num_layers": 4,
            "ffn_activation_fn": "silu",
            "ffn_use_gated": True,
            "norm_affine": True,
            "norm_type": "rms_norm",
            "qk_norm_affine": False,
            "qk_norm_type": "rms_norm",
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
        },
    }
    torch.manual_seed(0)
    vae = release_vae(MiniMaxH3ImageVAE(config).cuda().eval())
    for parameter in vae.decoder.parameters():
        parameter.data.normal_(0, 0.02)
    # 1024x1024 pixels: more 256px tiles than graph replicas, so replays overlap.
    latent = torch.randn(1, 24, 1, 64, 64, device="cuda")
    with torch.inference_mode():
        eager = vae.decode_latent(latent)
        replays = [vae.decode_latent(latent, use_cuda_graph=True) for _ in range(4)]
    assert len(next(iter(vae._decode_graphs.entries.values()))) > 1
    for replay in replays:
        assert torch.equal(replay, eager)


def test_dropped_graphed_vae_releases_immediately_and_next_capture_succeeds(release_vae):
    """Dropping a graphed VAE must release by refcount without invalidating later captures."""
    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")

    first_vae = _make_small_vae()
    first_vae.decode_latent(latent, use_cuda_graph=True)
    assert first_vae._decode_graphs is not None and len(first_vae._decode_graphs.entries) == 1
    torch.accelerator.synchronize()
    dead_vae = weakref.ref(first_vae)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del first_vae
        assert dead_vae() is None
    finally:
        if was_enabled:
            gc.enable()

    class _CyclicGraphOwner:
        def __init__(self, graph: torch.cuda.CUDAGraph) -> None:
            self.graph = graph
            self.cycle = self

    static = torch.zeros(4, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        static.add_(1)
    torch.cuda.current_stream().wait_stream(side)
    leaked_graph = torch.cuda.CUDAGraph()
    with pause_gc_during_capture(), torch.cuda.graph(leaked_graph, stream=side):
        static.add_(1)
    torch.accelerator.synchronize()
    stale_holder: list[torch.cuda.CUDAGraph] = [leaked_graph]
    del leaked_graph

    second_vae = release_vae(_make_small_vae())
    eager = second_vae.decode_latent(latent)

    injected: list[weakref.ReferenceType[_CyclicGraphOwner]] = []
    alive_after_churn: list[bool] = []
    collections_during_capture: list[int] = []
    gc_enabled_during_capture: list[bool] = []

    def record_collection(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and torch.cuda.is_current_stream_capturing():
            collections_during_capture.append(info["generation"])

    def inject_cycle_during_capture(_module, _inputs) -> None:
        if torch.cuda.is_current_stream_capturing():
            gc_enabled_during_capture.append(gc.isenabled())
            if stale_holder:
                owner = _CyclicGraphOwner(stale_holder.pop())
                injected.append(weakref.ref(owner))
                del owner
                churn: list[list[object]] = [[] for _ in range(32)]
                del churn
                alive_after_churn.append(injected[-1]() is not None)

    previous_threshold = gc.get_threshold()
    hook_handle = second_vae.post_quant_conv.register_forward_pre_hook(inject_cycle_during_capture)
    try:
        gc.collect()
        gc.callbacks.append(record_collection)
        gc.enable()
        gc.set_threshold(1, 1, 1)
        graphed = second_vae.decode_latent(latent, use_cuda_graph=True)
        gc_enabled_after_decode = gc.isenabled()
    finally:
        hook_handle.remove()
        if record_collection in gc.callbacks:
            gc.callbacks.remove(record_collection)
        gc.set_threshold(*previous_threshold)
        (gc.enable if was_enabled else gc.disable)()

    assert torch.equal(graphed, eager)
    assert len(injected) == 1
    assert alive_after_churn == [True]
    assert gc_enabled_during_capture and not any(gc_enabled_during_capture)
    assert gc_enabled_after_decode
    assert collections_during_capture == []
    torch.accelerator.synchronize()
    gc.collect()
    assert injected[0]() is None


def test_decoder_dtype_conversion_resets_and_recaptures_live_cuda_graphs(release_vae):
    """Converting decoder weights on a live graphed VAE must reset cached graphs and recapture cleanly."""
    vae = release_vae(_make_small_vae())
    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")

    vae.decode_latent(latent, use_cuda_graph=True)
    first_graphs = vae._decode_graphs
    assert first_graphs is not None and len(first_graphs.entries) == 1
    dead_graphs = weakref.ref(first_graphs)

    vae.prepare_decoder_weights(torch.float32)
    assert vae._decode_graphs is None
    assert first_graphs.entries == {}
    del first_graphs
    assert dead_graphs() is None

    recaptured = vae.decode_latent(latent, use_cuda_graph=True)
    again = vae.decode_latent(latent, use_cuda_graph=True)
    eager = vae.decode_latent(latent)
    assert vae._decode_graphs is not None and len(vae._decode_graphs.entries) == 1
    assert torch.equal(recaptured, eager)
    assert torch.equal(again, eager)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_tile_decode_matches_single_tile_and_bypasses_graphs(dtype):
    vae = _make_small_vae()
    if dtype is torch.bfloat16:
        vae.prepare_decoder_weights(torch.bfloat16)

    latent = torch.randn(1, 24, 1, 10, 14, device="cuda")
    # 160x224 pixels with 64px tiles / 16px min overlap produces multiple tiles with an uneven final batch at size 4.
    num_tiles = len(_split_tiles(10 * 16, 64, 16)[0]) * len(_split_tiles(14 * 16, 64, 16)[0])
    batch_size = 4
    assert num_tiles > batch_size and num_tiles % batch_size != 0

    with torch.no_grad():
        vae.decode_tile_batch_size = 1
        ref = vae.decode_latent(latent)
        vae.decode_tile_batch_size = batch_size
        batched = vae.decode_latent(latent, use_cuda_graph=True)

    # Batched decoding bypasses single-tile CUDA graph capture.
    assert vae._decode_graphs is None
    assert batched.shape == ref.shape and batched.dtype == ref.dtype
    if dtype is torch.float32:
        torch.testing.assert_close(batched, ref, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(batched, ref, rtol=2e-2, atol=3e-2)
        assert (batched - ref).abs().mean().item() < 3e-3
