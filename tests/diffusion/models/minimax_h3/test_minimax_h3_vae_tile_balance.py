# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for MiniMax H3 cross-clip encode tile balancing."""

import importlib.util
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
_PATH = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/vae_tile_balance.py"
_SPEC = importlib.util.spec_from_file_location("h3_vae_tile_balance_test", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
balance = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(balance)

_REMOTE_GATHER = None


@dataclass(frozen=True)
class Device:
    type: str


class Model:
    def __init__(self):
        self.training = False
        self.encoder = SimpleNamespace()
        self.encoder_tiling = True
        self.encoder_parallel = False
        self.stack_tiling = False
        self.isolated_first_frame = False
        self.isolated_last_frame = False
        self.isolated_key_frame = False
        self.parallel_tiling = False
        self.clip_length = 4
        self.token_drop = 0
        self.vae_ratio = 1
        self.seen = []

    def split_tiles(self, length, is_decoder=False):
        del is_decoder
        if length == 4:
            return [0, 2], [2, 2], [0]
        return [0], [length], []

    def encode(self, tile):
        self.seen.append(tile.clone())
        return tile

    def blend(self, previous, current, overlap, dim):
        del previous, overlap, dim
        return current

    def encode_temporal(self, x):
        return x + 1

    def _all_gather_tiled_results(self, tasks, num_tiles):
        return all_gather_var_shape(torch.stack(tasks), group=num_tiles)


class OverlapModel(Model):
    def __init__(self):
        super().__init__()
        self.token_drop = 1

    def split_tiles(self, length, is_decoder=False):
        del is_decoder
        if length == 5:
            return [0, 2], [3, 3], [1]
        return [0], [length], []

    def encode(self, tile):
        marker = tile[..., :1, :1]
        return tile + marker

    def blend(self, previous, current, overlap, dim):
        result = current.clone()
        if dim == -2:
            result[..., :overlap, :] = (previous[..., -overlap:, :] + current[..., :overlap, :]) / 2
        else:
            result[..., :, :overlap] = (previous[..., :, -overlap:] + current[..., :, :overlap]) / 2
        return result


def all_gather_var_shape(stacked, group=None):
    """Mirror the checkpoint's ``_AllGatherVarShape.forward``.

    That function returns a *tuple* with one entry per rank, each reshaped to
    the shape it had on its own rank (``parallel.py`` in the checkpoint bundle:
    ``return tuple(t[: math.prod(shape)].reshape(shape) for t, shape in ...)``).
    It is not a flat list in global tile order; the checkpoint's
    ``_all_gather_tiled_results`` is what turns the per-rank tuple into global
    order (``klvae.py``: ``for rank, rank_tensors in enumerate(gathered)``).
    """

    del group
    if _REMOTE_GATHER is None:
        return (stacked,)
    return (stacked, _REMOTE_GATHER)


class RatioModel(Model):
    """A 2x2 grid whose pixel overlap the VAE ratio may not divide."""

    def __init__(self, vae_ratio):
        super().__init__()
        self.vae_ratio = vae_ratio
        self.blend_widths = []

    def split_tiles(self, length, is_decoder=False):
        del is_decoder
        if length == 8:
            # Two 5-wide tiles with a 2-wide pixel overlap covering 8 exactly,
            # so the expected width is not confused with border clipping.
            return [0, 3], [5, 5], [2]
        return [0], [length], []

    def encode(self, tile):
        return tile

    def blend(self, previous, current, overlap, dim):
        del previous
        self.blend_widths.append((dim, overlap))
        return current


def test_config_is_disabled_by_default_and_validates_positive_integer():
    assert balance.resolve_video_tile_balance_max_tasks(None) is None
    assert balance.resolve_video_tile_balance_max_tasks({}) is None
    assert balance.resolve_video_tile_balance_max_tasks({balance._CONFIG_KEY: 96}) == 96
    for value in (0, -1, 1.5, True, "96"):
        with pytest.raises(ValueError, match="positive integer"):
            balance.resolve_video_tile_balance_max_tasks({balance._CONFIG_KEY: value})


def test_windows_rotate_remainders_and_cover_each_task_once():
    windows = balance._windows(chunks=3, tiles=10, max_tasks=10)
    assert [window["task_start"] % 8 for window in windows] == [0, 2, 4]
    assert [
        [len(balance._task_ids(window["task_start"], window["task_end"], rank, 8)) for rank in range(8)]
        for window in windows
    ] == [
        [2, 2, 1, 1, 1, 1, 1, 1],
        [1, 1, 2, 2, 1, 1, 1, 1],
        [1, 1, 1, 1, 2, 2, 1, 1],
    ]
    task_ids = []
    for window in windows:
        for rank in range(8):
            task_ids.extend(balance._task_ids(window["task_start"], window["task_end"], rank, 8))
    assert sorted(task_ids) == list(range(30))


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("training", True),
        ("encoder_tiling", False),
        ("encoder_parallel", True),
        ("stack_tiling", True),
        ("isolated_first_frame", True),
        ("isolated_last_frame", True),
        ("isolated_key_frame", True),
        ("encode", None),
        ("encoder", SimpleNamespace(loss_info={})),
    ],
)
def test_checkpoint_modes_use_native_encoding(attribute, value):
    model = Model()
    model.parallel_tiling = True
    setattr(model, attribute, value)
    adapter = SimpleNamespace(
        _device_target=Device("npu"),
        decode_only=False,
        model=model,
        _native_parallel_state=lambda: {"sp_size": 2, "sp_rank": 0, "sp_process_group": object()},
    )
    assert balance.install_video_tile_balance(adapter, 8)
    x = torch.zeros(1, 1, 8, 4, 4)
    with balance.video_encode_tile_balance_context():
        assert torch.equal(model.encode_temporal(x), x + 1)
    assert not model.seen


@pytest.mark.parametrize(
    ("frames", "world_size", "uneven_axis"),
    [
        pytest.param(0, 2, None, id="empty-input"),
        pytest.param(4, 2, None, id="one-clip"),
        pytest.param(8, 1, None, id="single-rank"),
        pytest.param(8, 5, None, id="empty-rank"),
        pytest.param(8, 2, "x_len", id="uneven-columns"),
        pytest.param(8, 2, "y_len", id="uneven-rows"),
    ],
)
def test_unsupported_tile_geometry(frames, world_size, uneven_axis):
    model = Model()
    x = torch.zeros(1, 1, frames, 4, 4)
    plan = balance._plan(model, x, world_size=world_size, max_tasks=8)
    if uneven_axis:
        plan[uneven_axis] = [1, 3]
    assert balance._unsupported(model, x, plan)


def test_tail_padding_is_clip_local_and_temporal_order_is_preserved():
    model = Model()
    x = torch.arange(1 * 1 * 5 * 4 * 4, dtype=torch.float32).reshape(1, 1, 5, 4, 4)
    plan = balance._plan(model, x, world_size=1, max_tasks=8)
    result = balance._run(model, x, plan, rank=0, group=None, all_gather_var_shape=None)

    assert plan["pad_frames"] == 3
    assert len(model.seen) == 8
    assert all(tile.shape[2] == 4 for tile in model.seen)
    for tile in model.seen[4:]:
        assert torch.equal(tile[:, :, 0], tile[:, :, 1])
        assert torch.equal(tile[:, :, 1], tile[:, :, 2])
        assert torch.equal(tile[:, :, 2], tile[:, :, 3])
    assert torch.equal(result[:, :, :4], x[:, :, :4])
    assert torch.equal(result[:, :, 4:], x[:, :, 4:].expand(-1, -1, 4, -1, -1))


def test_nonzero_overlap_blend_matches_per_clip_reference():
    model = OverlapModel()
    x = torch.arange(1 * 1 * 5 * 5 * 5, dtype=torch.float32).reshape(1, 1, 5, 5, 5)
    plan = balance._plan(model, x, world_size=1, max_tasks=8)

    def reference_clip(clip):
        raw = []
        for row in range(2):
            raw_row = []
            for column in range(2):
                tile = clip[..., row * 2 : row * 2 + 3, column * 2 : column * 2 + 3]
                raw_row.append(model.encode(tile))
            raw.append(raw_row)
        output_rows = []
        for row in range(2):
            output_row = []
            for column in range(2):
                tile = raw[row][column]
                if row:
                    tile = model.blend(raw[row - 1][column], tile, 1, -2)
                if column:
                    tile = model.blend(raw[row][column - 1], tile, 1, -1)
                output_row.append(tile[..., :-1, :] if row == 0 else tile)
            output_rows.append(
                torch.cat([tile[..., :, :-1] if index == 0 else tile for index, tile in enumerate(output_row)], -1)
            )
        return torch.cat(output_rows, -2)

    clips = [balance._clip(model, x, index, plan) for index in range(2)]
    expected = torch.cat([reference_clip(clip) for clip in clips], dim=2)[:, :, :-1]
    actual = balance._run(model, x, plan, rank=0, group=None, all_gather_var_shape=None)

    assert torch.equal(actual, expected)


def test_reassemble_restores_global_order_and_rejects_bad_counts():
    gathered = [
        torch.tensor([[0], [4], [8]]),
        torch.tensor([[1], [5]]),
        torch.tensor([[2], [6]]),
        torch.tensor([[3], [7]]),
    ]
    result = balance._reassemble(gathered, task_start=0, task_end=9, world_size=4)
    assert [int(item) for item in result] == list(range(9))
    # The checkpoint's gather returns a tuple; _reassemble must accept it as-is.
    result = balance._reassemble(tuple(gathered), task_start=0, task_end=9, world_size=4)
    assert [int(item) for item in result] == list(range(9))
    with pytest.raises(RuntimeError, match="unexpected task count"):
        balance._reassemble([gathered[0][:-1], *gathered[1:]], task_start=0, task_end=9, world_size=4)
    with pytest.raises(RuntimeError, match="3 ranks, expected 4"):
        balance._reassemble(gathered[:-1], task_start=0, task_end=9, world_size=4)


def test_gather_buffers_are_released_before_the_next_window():
    model = Model()
    x = torch.arange(8, dtype=torch.float32).view(1, 1, 8, 1, 1).expand(-1, -1, -1, 4, 4)
    plan = balance._plan(model, x, world_size=2, max_tasks=4)
    previous: list[weakref.ReferenceType[torch.Tensor]] = []

    def gather(stacked, group=None):
        assert all(ref() is None for ref in previous)
        # Both ranks see the same spatially uniform frames.
        buffers = (stacked.clone(), stacked.clone())
        previous.extend(weakref.ref(buffer) for buffer in buffers)
        return buffers

    result = balance._run(model, x, plan, rank=0, group=None, all_gather_var_shape=gather)
    assert len(previous) == 4
    assert torch.equal(result, x)


def test_empty_local_share_fails_before_the_collective():
    model = Model()
    x = torch.zeros(1, 1, 4, 4, 4)
    plan = balance._plan(model, x, world_size=8, max_tasks=4)
    assert plan["tiles"] == 4

    gathered_calls = []

    def gather(stacked, group=None):
        del group
        gathered_calls.append(stacked)
        return ()

    # Rank 5 of 8 owns nothing for four tasks; the checkpoint's own gather
    # raises "Found empty tasks on sp rank" in the same situation.
    with pytest.raises(ValueError, match="no local tasks on sp rank 5"):
        balance._run(model, x, plan, rank=5, group=None, all_gather_var_shape=gather)
    assert gathered_calls == [], "a rank with no task must not enter the collective alone"


def test_output_frame_count_matches_the_scheduler_contract():
    model = OverlapModel()
    x = torch.arange(1 * 1 * 5 * 5 * 5, dtype=torch.float32).reshape(1, 1, 5, 5, 5)
    plan = balance._plan(model, x, world_size=1, max_tasks=8)
    result = balance._run(model, x, plan, rank=0, group=None, all_gather_var_shape=None)

    assert result.shape[2] == plan["chunks"] * plan["clip_length"] - model.token_drop
    assert result.shape[2] == 2 * model.clip_length - model.token_drop


@pytest.mark.parametrize("vae_ratio", [1, 2, 3])
def test_blend_width_is_the_checkpoint_floor_division(vae_ratio):
    model = RatioModel(vae_ratio)
    x = torch.zeros(1, 1, 8, 8, 8)
    plan = balance._plan(model, x, world_size=1, max_tasks=8)
    result = balance._run(model, x, plan, rank=0, group=None, all_gather_var_shape=None)

    latent_overlap = 2 // vae_ratio
    # _blend_clip walks the 2x2 grid row-major: (0,1) blends x, (1,0) and
    # (1,1) blend y, (1,1) then blends x. The width is floor(overlap / ratio)
    # exactly as the checkpoint computes it, and a zero width still calls the
    # blend (only the trailing trim is skipped). Run once per clip.
    per_clip = [
        (-1, latent_overlap),
        (-2, latent_overlap),
        (-2, latent_overlap),
        (-1, latent_overlap),
    ]
    assert model.blend_widths == per_clip * plan["chunks"]
    # 5 + 5 pixel - latent overlap, i.e. the checkpoint's own arithmetic.
    assert result.shape[-2] == 10 - latent_overlap
    assert result.shape[-1] == 10 - latent_overlap


def test_install_is_npu_only_idempotent_and_context_scoped():
    model = Model()
    adapter = SimpleNamespace(
        _device_target=Device("cpu"),
        decode_only=False,
        model=model,
        _native_parallel_state=lambda: {"sp_size": 2, "sp_rank": 0, "sp_process_group": object()},
    )
    assert balance.install_video_tile_balance(adapter, 8) is False

    adapter._device_target = Device("npu")
    assert balance.install_video_tile_balance(adapter, 8) is True
    assert balance.install_video_tile_balance(adapter, 8) is True
    original = torch.zeros(1, 1, 8, 4, 4)
    assert torch.equal(model.encode_temporal(original), original + 1)

    model.parallel_tiling = True
    unsupported = original.to(torch.float16)
    with balance.video_encode_tile_balance_context():
        assert torch.equal(model.encode_temporal(unsupported), unsupported + 1)


@pytest.mark.parametrize(
    ("parallel_tiling", "shape"),
    [
        pytest.param(False, (1, 1, 8, 4, 4), id="parallel-tiling-disabled"),
        pytest.param(True, (1, 1, 4, 4), id="non-5d-input"),
    ],
)
def test_active_context_falls_back_before_querying_parallel_state(parallel_tiling, shape):
    model = Model()
    model.parallel_tiling = parallel_tiling
    adapter = SimpleNamespace(
        _device_target=Device("npu"),
        decode_only=False,
        model=model,
        _native_parallel_state=lambda: pytest.fail("parallel state must not be queried"),
    )
    assert balance.install_video_tile_balance(adapter, 8) is True
    # Synthetic inputs keep each fallback guard independently testable.
    x = torch.zeros(shape, dtype=torch.float32)

    with balance.video_encode_tile_balance_context():
        assert torch.equal(model.encode_temporal(x), x + 1)


def test_opted_in_npu_reports_missing_checkpoint_collective(monkeypatch):
    model = Model()
    empty_gather = FunctionType((lambda *_: None).__code__, {})
    monkeypatch.setattr(model, "_all_gather_tiled_results", empty_gather)
    adapter = SimpleNamespace(_device_target=Device("npu"), decode_only=False, model=model)
    with pytest.raises(ValueError, match="h3_vae_encode_tile_balance_max_tasks.*all_gather_var_shape"):
        balance.install_video_tile_balance(adapter, 8)


def test_installed_wrapper_runs_two_clip_parallel_candidate():
    global _REMOTE_GATHER

    model = Model()
    model.parallel_tiling = True
    adapter = SimpleNamespace(
        _device_target=Device("npu"),
        decode_only=False,
        model=model,
        _native_parallel_state=lambda: {"sp_size": 2, "sp_rank": 0, "sp_process_group": object()},
    )
    assert balance.install_video_tile_balance(adapter, 8) is True
    x = torch.arange(1 * 1 * 5 * 4 * 4, dtype=torch.float32).reshape(1, 1, 5, 4, 4)
    plan = balance._plan(model, x, world_size=2, max_tasks=8)
    remote = []
    for task_index in balance._task_ids(0, 8, rank=1, world_size=2):
        clip_index, tile_index = divmod(task_index, plan["tiles"])
        row, column = divmod(tile_index, plan["tile_grid"][1])
        clip = balance._clip(model, x, clip_index, plan)
        remote.append(
            clip[
                ...,
                plan["y_idx"][row] : plan["y_idx"][row] + plan["y_len"][row],
                plan["x_idx"][column] : plan["x_idx"][column] + plan["x_len"][column],
            ]
        )
    _REMOTE_GATHER = torch.stack(remote)
    try:
        with balance.video_encode_tile_balance_context():
            result = model.encode_temporal(x)
    finally:
        _REMOTE_GATHER = None

    assert plan["windows"] == [
        {
            "clip_start": 0,
            "clip_end": 2,
            "task_start": 0,
            "task_end": 8,
        }
    ]
    assert torch.equal(result[:, :, :4], x[:, :, :4])
    assert torch.equal(result[:, :, 4:], x[:, :, 4:].expand(-1, -1, 4, -1, -1))


def test_context_restores_after_error():
    assert balance._ACTIVE.get() is False
    with pytest.raises(RuntimeError, match="stop"):
        with balance.video_encode_tile_balance_context():
            assert balance._ACTIVE.get() is True
            raise RuntimeError("stop")
    assert balance._ACTIVE.get() is False
