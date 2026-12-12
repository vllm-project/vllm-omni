# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the tile-shortage guards in the MiniMax-H3 video VAE."""

import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

RATIO = 16
# The checkpoint keeps two independent grids -- ``split_tiles`` selects
# ``decoder_tile_size``/``decoder_tile_overlap_min`` when ``is_decoder`` is set
# and ``tile_size``/``tile_overlap_min`` otherwise. The shipped H3 config leaves
# both at 256/64, so the two happen to coincide there, but that is a config
# coincidence. The double deliberately gives them different values so that
# passing the wrong flag changes the tile count and fails a test.
TILE_SIZE, OVERLAP = 256, 64  # decoder, matching the shipped config
ENCODER_TILE_SIZE, ENCODER_OVERLAP = 128, 32


class _FakeCheckpointModel:
    """The parts of the checkpoint's AutoencoderKL the guard touches."""

    def __init__(self):
        self.vae_ratio = RATIO
        self.parallel_tiling = True
        self.decoded_with = []

    def split_tiles(self, input_len, is_decoder=False):
        """Same grid arithmetic as the checkpoint, on pixel dimensions."""
        tile = TILE_SIZE if is_decoder else ENCODER_TILE_SIZE
        overlap = OVERLAP if is_decoder else ENCODER_OVERLAP
        if tile >= input_len:
            return [0], [input_len], []
        n = -(-input_len // tile)
        while tile * n - overlap * (n - 1) - input_len < 0:
            n += 1
        return list(range(n)), [tile] * n, [overlap] * (n - 1)


def _vae(parallel_size, state):
    """A stand-in instance: the guard only reads .model/.remote/.parallel_size."""
    module = types.ModuleType("fake_ckpt.parallel")
    module.__dict__["get_parallel_state"] = lambda: state
    sys.modules.setdefault("fake_ckpt", types.ModuleType("fake_ckpt"))
    sys.modules["fake_ckpt.parallel"] = module

    remote = type("Remote", (), {"__module__": "fake_ckpt.klvae"})()

    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.model = _FakeCheckpointModel()
    vae.remote = remote
    vae.parallel_size = parallel_size
    return vae


def _latent(h, w):
    return torch.zeros(1, 24, 9, h, w)


@pytest.mark.parametrize(
    ("h", "w", "expected"),
    [
        (16, 16, 1),  # 256x256 px -> single tile
        (24, 16, 2),  # 384x256 px
        (24, 24, 4),  # 384x384 px
        (48, 84, 28),  # 768x1344 px, the shipped H3 request
        (96, 168, 112),  # 1536x2688 px, a larger canvas the request path also allows
    ],
)
def test_tile_count_matches_the_checkpoint_grid(h, w, expected):
    assert MiniMaxH3VideoVAE._decoder_tile_count(_vae(1, {}), _latent(h, w)) == expected


@pytest.mark.parametrize(("h", "w", "decoder_tiles", "encoder_tiles"), [(16, 16, 1, 9), (24, 24, 4, 16)])
def test_tile_count_uses_the_decoder_grid_not_the_encoder_one(h, w, decoder_tiles, encoder_tiles):
    """Passing ``is_decoder=False`` would silently change the count, so pin it."""
    vae = _vae(1, {})
    assert MiniMaxH3VideoVAE._decoder_tile_count(vae, _latent(h, w)) == decoder_tiles

    px_h, px_w = h * RATIO, w * RATIO
    as_encoder = len(vae.model.split_tiles(px_h, False)[0]) * len(vae.model.split_tiles(px_w, False)[0])
    assert as_encoder == encoder_tiles != decoder_tiles


def test_rank_local_tiling_restores_the_group_state():
    state = {"sp_size": 4, "sp_rank": 2, "sp_enabled": True, "sp_process_group": "pg"}
    vae = _vae(4, state)

    with vae._rank_local_tiling():
        assert state["sp_size"] == 1
        assert state["sp_rank"] == 0
        assert state["sp_enabled"] is False
        assert state["sp_process_group"] is None
        assert vae.model.parallel_tiling is False

    assert state == {"sp_size": 4, "sp_rank": 2, "sp_enabled": True, "sp_process_group": "pg"}
    assert vae.model.parallel_tiling is True


def test_rank_local_tiling_restores_after_an_exception():
    state = {"sp_size": 4, "sp_rank": 1, "sp_enabled": True, "sp_process_group": "pg"}
    vae = _vae(4, state)

    with pytest.raises(RuntimeError, match="decode failed"):
        with vae._rank_local_tiling():
            raise RuntimeError("decode failed")

    assert state["sp_size"] == 4
    assert vae.model.parallel_tiling is True


# ---------------------------------------------------------------------------
# Dispatch: every one of these calls ``decode_latent``, so deleting the guard
# turns the whole matrix red rather than leaving it green.
# ---------------------------------------------------------------------------


class _RecordingProcessor:
    @staticmethod
    def revert_tensor(decoded):
        return decoded


def _dispatch_vae(parallel_size):
    """A VAE whose ``decode_base`` records the parallel state it ran under."""
    state = {
        "group_size": parallel_size,
        "group_rank": 0,
        "local_process_group": object(),
        "sp_size": parallel_size,
        "sp_rank": 0,
        "sp_enabled": True,
        "sp_process_group": object(),
        "tp_size": 1,
        "tp_rank": 0,
    }
    vae = _vae(parallel_size, state)
    vae.config_dict = {
        "latent_channels": 24,
        "latents_mean": [0.0] * 24,
        "latents_std": [1.0] * 24,
    }
    vae.model.processor = _RecordingProcessor()

    seen = {}

    def decode_base(sample):
        seen["sp_size"] = state["sp_size"]
        seen["sp_enabled"] = state["sp_enabled"]
        seen["sp_process_group"] = state["sp_process_group"]
        seen["parallel_tiling"] = vae.model.parallel_tiling
        # the guard never inspects the decoded shape, so keep it small
        return torch.zeros(1, 3, 2, 4, 4)

    vae.model.decode_base = decode_base
    return vae, state, seen


@pytest.mark.parametrize(
    ("parallel_size", "h", "w", "falls_back"),
    [
        (4, 24, 16, True),  # 2 tiles, ranks 2 and 3 would get none
        (4, 16, 16, True),  # 1 tile
        (4, 24, 24, False),  # 4 tiles, exactly enough
        (4, 48, 84, False),  # 28 tiles, the shipped 768x1344 request
        (4, 96, 168, False),  # 112 tiles, 1536x2688
        (2, 24, 16, False),  # 2 tiles across 2 ranks
        (1, 16, 16, False),  # never parallel, nothing to guard
    ],
)
def test_decode_latent_falls_back_exactly_when_tiles_are_short(parallel_size, h, w, falls_back):
    """Fewer tiles than ranks is the hang condition; equal or more is fine."""
    vae, _, seen = _dispatch_vae(parallel_size)

    MiniMaxH3VideoVAE.decode_latent(vae, _latent(h, w))

    # only the guard clears ``parallel_tiling``, so it is the signal that it fired
    assert (seen["parallel_tiling"] is False) is falls_back
    assert seen["sp_size"] == (1 if falls_back else parallel_size)


def test_decode_latent_isolates_and_restores_the_whole_group_state():
    """1 tile, 4 ranks: ``decode_base`` must observe rank-local tiling."""
    vae, state, seen = _dispatch_vae(4)

    frames = MiniMaxH3VideoVAE.decode_latent(vae, _latent(16, 16))

    assert seen["sp_size"] == 1
    assert seen["sp_enabled"] is False
    assert seen["sp_process_group"] is None
    assert seen["parallel_tiling"] is False
    assert frames.ndim == 5 and frames.dtype is torch.float32
    # the group state is restored once decode returns
    assert state["sp_size"] == 4 and state["sp_enabled"] is True
    assert vae.model.parallel_tiling is True


def test_decode_latent_leaves_the_group_state_alone_when_the_grid_is_large_enough():
    """The shipped 768x1344 request is 28 tiles: the guard must not fire."""
    vae, state, seen = _dispatch_vae(4)

    MiniMaxH3VideoVAE.decode_latent(vae, _latent(48, 84))

    assert seen["sp_size"] == 4
    assert seen["sp_enabled"] is True
    assert seen["sp_process_group"] is state["sp_process_group"]
    assert seen["parallel_tiling"] is True


class _StackRecordingModel(_FakeCheckpointModel):
    """Records the tiling state a native decode observes."""

    def __init__(self):
        super().__init__()
        self.stack_tiling = False
        self.seen = []

    def _run_tile_tasks(self, tiles, indices, forward, stack_tiling, cls_agg=None):
        self.seen.append(("run", stack_tiling))
        return [forward(tile) for tile in tiles]

    def _adaptive_decode(self, clip):
        self.seen.append(("decode", self.stack_tiling, self._run_tile_tasks.__name__))
        decoded = self._run_tile_tasks([clip], [0], lambda tile: tile, self.stack_tiling)
        return decoded[0]


@pytest.mark.parametrize("stack_decode_tiles", [False, True])
def test_native_window_fallback_keeps_the_native_tiling_context(stack_decode_tiles):
    """A W1 fallback must decode exactly like scheduling-off, stacked batching included."""
    model = _StackRecordingModel()
    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.model = model
    vae.parallel_size = 1
    vae.stack_decode_tiles = stack_decode_tiles
    vae.max_stacked_decode_tiles = 7
    clip = _latent(2, 2)

    decoded = vae._decode_temporal_window([clip], contexts=[(0, 2, 0, 0)], native_fallback=True)

    assert len(decoded) == 1 and torch.equal(decoded[0], clip)
    runner = "run_bounded" if stack_decode_tiles else "_run_tile_tasks"
    assert model.seen == [("decode", stack_decode_tiles, runner), ("run", stack_decode_tiles)]
    # the temporary stacking state is restored after the fallback returns
    assert model.stack_tiling is False
    assert model.parallel_tiling is True


def _control_vae(parallel_size):
    vae, state, seen = _dispatch_vae(parallel_size)
    vae.parameters = lambda: iter([torch.zeros(1)])
    # Control requests use the checkpoint's shipped 256/64 encoder grid.
    vae.model.split_tiles = lambda length, is_decoder=False: _FakeCheckpointModel.split_tiles(vae.model, length, True)

    def encode_temporal(pixels):
        seen.update(state)
        seen["parallel_tiling"] = vae.model.parallel_tiling
        return torch.zeros(1, 48, 1, 2, 2)

    vae.model.encode_temporal = encode_temporal
    return vae, state, seen


@pytest.mark.parametrize(
    ("parallel_size", "height", "width", "expected_size", "expected_tiling"),
    [
        (4, 384, 256, 1, False),  # two tiles: two ranks would get no work
        (4, 256, 256, 1, False),  # one tile: three ranks would get no work
        (4, 384, 384, 4, True),  # four tiles: keep normal parallel encoding
        (1, 256, 256, 1, False),  # clear a stale parallel_tiling flag
    ],
)
def test_control_encode_uses_safe_tiling_and_restores_state(
    parallel_size, height, width, expected_size, expected_tiling
):
    vae, state, seen = _control_vae(parallel_size)
    saved_state = dict(state)

    latent = vae.encode_control_latents(torch.zeros(1, 3, 1, height, width))

    assert seen["sp_size"] == expected_size
    assert seen["parallel_tiling"] is expected_tiling
    if parallel_size > 1 and not expected_tiling:
        assert seen["sp_enabled"] is False
        assert seen["sp_process_group"] is None
    assert latent.shape == (1, 24, 1, 2, 2)
    assert state == saved_state
    assert vae.model.parallel_tiling is True


@pytest.mark.parametrize("parallel_size", [1, 4])
def test_control_encode_restores_state_after_error(parallel_size):
    vae, state, seen = _control_vae(parallel_size)
    saved_state = dict(state)
    record_encode = vae.model.encode_temporal

    def fail_encode(pixels):
        record_encode(pixels)
        raise RuntimeError("encode failed")

    vae.model.encode_temporal = fail_encode
    with pytest.raises(RuntimeError, match="encode failed"):
        vae.encode_control_latents(torch.zeros(1, 3, 1, 256, 256))

    assert seen["sp_size"] == 1
    assert seen["parallel_tiling"] is False
    assert state == saved_state
    assert vae.model.parallel_tiling is True


@pytest.mark.parametrize("enabled", [False, True])
def test_opt_in_preserves_real_group_for_request_local_planning(enabled):
    vae, state, seen = _dispatch_vae(4)
    vae.enable_temporal_scheduling = enabled
    vae._temporal_scheduling_available = True
    original_state = dict(state)
    for h, w in [(16, 16), (48, 84), (24, 32), (16, 16)]:
        vae.decode_latent(_latent(h, w))
        assert seen["sp_size"] == (1 if not enabled and h == w == 16 else 4)
        assert state == original_state
        assert vae.model.parallel_tiling is True


def test_native_stacked_decode_active_matches_the_stacked_path():
    """Eligibility must follow the same conditions as ``_stacked_decode_tiles``."""
    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.model = SimpleNamespace(stack_tiling=False)
    vae.stack_decode_tiles = True
    assert vae._native_stacked_decode_active() is True

    vae.stack_decode_tiles = False
    assert vae._native_stacked_decode_active() is False

    vae.stack_decode_tiles = True
    del vae.model.stack_tiling
    assert vae._native_stacked_decode_active() is False


@pytest.mark.parametrize("enabled", [False, True])
def test_temporal_flag_off_keeps_native_tiling_context(enabled):
    """Scheduling-off is the native-decode control; enabling it installs hooks."""
    vae, _, _ = _dispatch_vae(4)
    vae.enable_temporal_scheduling = enabled
    vae._temporal_scheduling_available = True
    vae.stack_decode_tiles = True
    contexts = []

    def context(latent):
        contexts.append(latent)
        return nullcontext()

    vae._decode_tiling_context = context
    MiniMaxH3VideoVAE.decode_latent(vae, _latent(48, 84))

    assert (len(contexts) == 1) is (not enabled)
