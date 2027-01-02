# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeExecutor,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class E2EOperator:
    """tiles with (2, 3) -- (H,W)"""

    def split(self, z):
        rows_num = 2
        cols_num = 3

        h_size = z.shape[0]
        w_size = z.shape[1]

        tasks: list[TileTask] = []
        for i in range(rows_num):
            for j in range(cols_num):
                tasks.append(
                    TileTask(
                        tile_id=len(tasks),
                        grid_coord=(i, j),
                        tensor=z[
                            ((i * h_size) // rows_num) : (((i + 1) * h_size) // rows_num),
                            ((j * w_size) // cols_num) : (((j + 1) * w_size) // cols_num),
                        ],
                    )
                )

        grid_spec = GridSpec(
            split_dims=(0, 1),
            grid_shape=(2, 3),
        )
        return tasks, grid_spec

    def exec(self, task: TileTask):
        return torch.full_like(task.tensor, fill_value=task.tile_id)

    def merge(self, coord_tensor_map, grid_spec):
        tiles = []
        for r in range(grid_spec.grid_shape[0]):
            row_tiles = []
            for c in range(grid_spec.grid_shape[1]):
                coord = (r, c)
                row_tiles.append(coord_tensor_map[coord])
            tiles.append(torch.cat(row_tiles, dim=1))
        return torch.cat(tiles, dim=0)


@dataclass
class FakeWorldGroup:
    device_group: object
    cpu_group: object = None


class DummyMixin(DistributedVaeMixin):
    def __init__(self):
        self.use_tiling = True
        self.distributed_executor = DistributedVaeExecutor()
        self.distributed_executor.set_parallel_size(2)


@pytest.fixture(autouse=True)
def mock_dist(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dist, "get_backend", lambda *args, **kwargs: "nccl")
    monkeypatch.setattr(dist, "get_world_size", lambda *args, **kwargs: 2)
    monkeypatch.setattr(dist, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "gather", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "broadcast", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def mock_world_group(monkeypatch: pytest.MonkeyPatch):
    group = object()
    monkeypatch.setattr(
        "vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor.get_world_group",
        lambda: FakeWorldGroup(device_group=group),
    )
    return group


@pytest.fixture(autouse=True)
def mock_dist_vae_executor(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(DistributedVaeExecutor, "broadcast_tensor", lambda self, x: x)


# ============================
# Unitest
# ============================


def test_uses_dedicated_world_device_group(mock_world_group):
    executor = DistributedVaeExecutor()
    assert executor.group is mock_world_group


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("backend", ["nccl", "gloo", "hccl"])
def test_gather_receive_allocation_policy(monkeypatch, rank: int, backend: str):
    executor = DistributedVaeExecutor()
    executor.rank = rank
    monkeypatch.setattr(dist, "get_backend", lambda group: backend)
    tensor = torch.arange(4, dtype=torch.float32)
    allocations = []
    empty_like = torch.empty_like
    guard_active = False
    sync_errors = executor._sync_errors

    @contextmanager
    def allocation_guard(stage):
        nonlocal guard_active
        with sync_errors(stage):
            guard_active = True
            yield
            guard_active = False

    def allocate(source):
        assert guard_active, "receive allocation must participate in error agreement"
        allocations.append(source)
        return empty_like(source)

    def gather(source, *, gather_list, dst, group):
        assert backend != "hccl" and not guard_active
        assert source is tensor and dst == 0 and group is executor.group
        if rank == 0:
            assert len(gather_list) == executor.world_size
            for peer, result in enumerate(gather_list):
                result.copy_(source + peer)
        else:
            assert gather_list is None

    def all_gather(gather_list, source, *, group):
        assert backend == "hccl" and not guard_active
        assert source is tensor and group is executor.group
        assert len(gather_list) == executor.world_size
        for peer, result in enumerate(gather_list):
            result.copy_(source + peer)

    monkeypatch.setattr(executor, "_sync_errors", allocation_guard)
    monkeypatch.setattr(torch, "empty_like", allocate)
    monkeypatch.setattr(dist, "gather", gather)
    monkeypatch.setattr(dist, "all_gather", all_gather)
    result = executor.gather_tensors(tensor)
    assert len(allocations) == (executor.world_size if rank == 0 or backend == "hccl" else 0)
    if rank == 0:
        for peer, output in enumerate(result):
            torch.testing.assert_close(output, tensor + peer)
            assert output.data_ptr() != tensor.data_ptr()
    else:
        assert result is None


@pytest.mark.parametrize("rank", [0, 1])
def test_hccl_receive_oom_is_reported_before_collective(monkeypatch, rank: int):
    executor = DistributedVaeExecutor()
    executor.rank = rank
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")

    def fail_allocation(source):
        raise torch.OutOfMemoryError("injected receive allocation failure")

    def unexpected_collective(*args, **kwargs):
        pytest.fail("data collective must not run after receive allocation failure")

    monkeypatch.setattr(torch, "empty_like", fail_allocation)
    monkeypatch.setattr(dist, "gather", unexpected_collective)
    monkeypatch.setattr(dist, "all_gather", unexpected_collective)
    with pytest.raises(torch.OutOfMemoryError, match="Distributed VAE gather allocation failed"):
        executor.gather_tensors(torch.zeros(4))


def _xccl_executor(monkeypatch, rank: int):
    """Executor on a mocked ``xccl`` group; counts workspace allocations."""
    executor = DistributedVaeExecutor()
    executor.rank = rank
    monkeypatch.setattr(dist, "get_backend", lambda group: "xccl")
    calls: dict[str, Any] = {"collectives": [], "allocs": 0}
    empty = torch.empty

    def counting_empty(*args, **kwargs):
        calls["allocs"] += 1
        return empty(*args, **kwargs)

    def all_gather_into_tensor(output, source, *, group):
        assert group is executor.group and source.is_contiguous()
        assert output.shape == (executor.world_size, *source.shape)
        calls["collectives"].append(output.data_ptr())
        for peer in range(executor.world_size):
            output[peer].copy_(source + peer)

    def unexpected(*args, **kwargs):
        pytest.fail("xccl gather must land in the persistent workspace")

    monkeypatch.setattr(torch, "empty", counting_empty)
    monkeypatch.setattr(torch, "empty_like", unexpected)
    monkeypatch.setattr(dist, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(dist, "all_gather", unexpected)
    monkeypatch.setattr(dist, "gather", unexpected)
    return executor, calls


@pytest.mark.parametrize("rank", [0, 1])
def test_xccl_gather_reuses_persistent_workspace(monkeypatch, rank: int):
    """XCCL keeps a registration per receive address: the address must be stable."""
    executor, calls = _xccl_executor(monkeypatch, rank)
    tile = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    first = executor.gather_tensors(tile)
    assert calls["allocs"] == 1  # every rank allocates its workspace once
    if rank == 0:
        assert [out.data_ptr() for out in first] == [
            calls["collectives"][0] + peer * tile.numel() * tile.element_size() for peer in range(executor.world_size)
        ]
        for peer, out in enumerate(first):
            torch.testing.assert_close(out, tile + peer, rtol=0, atol=0)
    else:
        assert first is None

    second = executor.gather_tensors(tile * 2)
    if rank == 0:
        for peer, out in enumerate(second):
            torch.testing.assert_close(out, tile * 2 + peer, rtol=0, atol=0)
    smaller = executor.gather_tensors(torch.ones(3, dtype=torch.float32))
    assert calls["allocs"] == 1  # same and smaller geometries reuse it
    assert calls["collectives"][1] == calls["collectives"][0] == calls["collectives"][2]
    if rank == 0:
        assert [out.tolist() for out in smaller] == [[1.0 + p] * 3 for p in range(executor.world_size)]

    executor.gather_tensors(torch.zeros(4, 3, dtype=torch.float32))
    assert calls["allocs"] == 2  # a larger geometry grows the workspace once
    executor.gather_tensors(torch.zeros(4, 3, dtype=torch.float32))
    assert calls["allocs"] == 2
    assert calls["collectives"][3] == calls["collectives"][4]
    assert set(executor._gather_workspaces) == {"tile"}


def test_xccl_gather_slots_do_not_alias(monkeypatch):
    """Meta and tile results are alive together, so they need separate blocks."""
    executor, calls = _xccl_executor(monkeypatch, 0)
    meta = executor.gather_tensors(torch.zeros(2, 3, dtype=torch.int64), slot="meta")
    tiles = executor.gather_tensors(torch.ones(2, 3, dtype=torch.bfloat16), slot="tile")
    assert calls["allocs"] == 2 and set(executor._gather_workspaces) == {"meta", "tile"}
    assert meta[0].untyped_storage().data_ptr() != tiles[0].untyped_storage().data_ptr()
    assert [m.sum().item() for m in meta] == [0, 6]
    executor.gather_tensors(torch.zeros(2, 3, dtype=torch.int64), slot="meta")
    executor.gather_tensors(torch.ones(2, 3, dtype=torch.bfloat16), slot="tile")
    assert calls["allocs"] == 2
    assert calls["collectives"][:2] == calls["collectives"][2:]


@pytest.mark.parametrize("rank", [0, 1])
def test_xccl_workspace_oom_is_reported_before_collective(monkeypatch, rank: int):
    executor, _ = _xccl_executor(monkeypatch, rank)

    def fail_allocation(*args, **kwargs):
        raise torch.OutOfMemoryError("injected workspace allocation failure")

    monkeypatch.setattr(torch, "empty", fail_allocation)
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda *a, **k: pytest.fail("collective after OOM"))
    with pytest.raises(torch.OutOfMemoryError, match="Distributed VAE gather allocation failed"):
        executor.gather_tensors(torch.zeros(4))


@pytest.mark.parametrize("return_view", [False, True])
def test_xccl_execute_result_survives_next_decode(monkeypatch, return_view: bool):
    """A merge that returns a gathered tile must not hand out a workspace view."""
    executor, calls = _xccl_executor(monkeypatch, 0)
    executor.world_size = 1

    class Operator(E2EOperator):
        def merge(self, coord_tensor_map, grid_spec):
            if return_view:
                return coord_tensor_map[(1, 2)]
            return super().merge(coord_tensor_map, grid_spec)

    first = executor.execute(torch.zeros(4, 6), Operator(), broadcast_result=False)
    expected = first.clone()

    class Overwrite(Operator):
        def exec(self, task):
            return torch.full_like(task.tensor, fill_value=-1.0)

    executor.execute(torch.zeros(4, 6), Overwrite(), broadcast_result=False)
    assert calls["collectives"][1] == calls["collectives"][3]  # second decode reused the tile block
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    tile_block = executor._gather_workspaces["tile"].untyped_storage().data_ptr()
    assert first.untyped_storage().data_ptr() != tile_block


def test_publish_tensor_broadcasts_from_rank0(monkeypatch):
    executor = DistributedVaeExecutor()
    executor.rank = 1
    tensor = torch.zeros(3)

    def broadcast(source, *, src, group):
        assert src == 0 and group is executor.group
        source.fill_(5.0)

    monkeypatch.setattr(dist, "broadcast", broadcast)
    executor._publish_tensor(tensor)
    torch.testing.assert_close(tensor, torch.full((3,), 5.0))


@pytest.mark.parametrize("override", [None, torch.int32])
def test_control_tensors_use_executor_dtype(monkeypatch, override):
    """Every control tensor crossing a collective follows ``_control_dtype``.

    The default case leaves the executor untouched and expects int64, so an
    accidental change of the shared default fails it. The second case overrides
    the hook with int32, which is what the 310P patch installs because 310P HCCL
    accepts INT8/INT16/INT32/FP16/FP32 only and an int64 all_reduce there agrees
    no padding shape. A site that hard-codes the other dtype fails one of them.
    """
    control_dtype = torch.int64 if override is None else override
    executor = DistributedVaeExecutor()
    executor.rank = 0
    if override is not None:
        executor._control_dtype = override
    reduced, published = [], []

    def all_reduce(tensor, *, op, group):
        reduced.append((tensor.dtype, tuple(tensor.shape)))

    def publish(tensor):
        published.append((tensor.dtype, tuple(tensor.shape)))

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(executor, "_publish_tensor", publish)

    executor._compute_global_padding_shape([(0, torch.zeros((2, 3)))], 3, "cpu")
    grid_spec = GridSpec(split_dims=(1, 2), grid_shape=(1, 1))
    _, meta_tensor = executor._pack_local_tiles(
        [(0, torch.ones((2, 3, 4)))], [1, 2, 3, 4], grid_spec, device="cpu", dtype=torch.float32
    )
    result = executor._sync_final_result(torch.zeros((1, 3, 4, 5)), 4, "cpu", torch.float32)

    # The error-agreement status is a scalar and stays int32 on every backend.
    assert [entry for entry in reduced if entry[1] != ()] == [(control_dtype, (4,))]
    assert meta_tensor.dtype == control_dtype
    assert result.shape == (1, 3, 4, 5)
    assert published == [(control_dtype, (4,)), (torch.float32, (1, 3, 4, 5))]


def test_balance_tasks():
    executor = DistributedVaeExecutor()
    workloads = [2, 5, 13, 8, 2, 4]  # each is 17
    tasks = [TileTask(0, (i,), torch.tensor([i]), workload=load) for i, load in enumerate(workloads)]
    assigned = executor._balance_tasks(tasks, num_rank=2)
    assert len(assigned) == 2
    total_work = [sum(t.workload for t in group) for group in assigned]
    assert total_work[0] == total_work[1]

    executor.parallel_size = 2
    executor.world_size = 3
    for rank in range(3):
        executor.rank = rank
        assert executor.local_tasks(tasks) == (assigned[rank] if rank < 2 else [])


def test_compute_global_padding_shape():
    executor = DistributedVaeExecutor()
    executor.rank = 0

    local_results = [(0, torch.zeros((2, 3))), (1, torch.zeros((4, 2)))]
    shape = executor._compute_global_padding_shape(local_results, 2, "cpu")

    assert shape == [2, 4, 3]


def test_pack_and_unpack():
    executor = DistributedVaeExecutor()
    executor.world_size = 1

    grid_spec = GridSpec(split_dims=(0, 1), grid_shape=(2, 2))

    # ======================
    # pack
    # ======================
    local_results = [(0, torch.tensor([[1, 2], [3, 4]]))]

    global_shape = [3, 3, 3]  # (tiles, H, W)

    tile_tensor, meta_tensor = executor._pack_local_tiles(
        local_results, global_shape, grid_spec, device="cpu", dtype=torch.int64
    )

    # check pack
    assert tile_tensor.shape == torch.Size(global_shape)
    assert meta_tensor.shape == (global_shape[0], len(grid_spec.split_dims) + 1)
    assert meta_tensor[0, 0] == 0
    assert meta_tensor[0, 1] == 2
    assert meta_tensor[0, 2] == 2

    # ======================
    # unpack
    # ======================
    meta_gather = [meta_tensor]
    tile_gather = [tile_tensor]

    tid_coord_map = {0: (0, 0)}

    coord_tensor_map = executor._unpack_tiles(meta_gather, tile_gather, grid_spec, tid_coord_map)

    # check unpack
    assert torch.equal(coord_tensor_map[(0, 0)], torch.tensor([[1, 2], [3, 4]]))


def test_is_distributed_enabled():
    mixin = DummyMixin()
    assert mixin.is_distributed_enabled() is True

    mixin.use_tiling = False
    assert mixin.is_distributed_enabled() is False


@pytest.mark.parametrize("boundary", ["gather", "merge"])
@pytest.mark.parametrize("return_view", [False, True])
def test_execute_releases_copied_buffers(monkeypatch, boundary: str, return_view: bool):
    """Copied tile/send buffers must not overlap the next allocation phase."""
    executor = DistributedVaeExecutor()
    executor.world_size = 1
    decoded_refs = []
    packed_ref = None

    class Operator(E2EOperator):
        def exec(self, task):
            output = super().exec(task)
            decoded_refs.append(weakref.ref(output))
            return output

        def merge(self, coord_tensor_map, grid_spec):
            if boundary == "merge":
                assert packed_ref is not None and packed_ref() is None
            if return_view:
                # The returned view must retain gathered storage independently.
                return coord_tensor_map[(1, 2)]
            return super().merge(coord_tensor_map, grid_spec)

    def gather(tensor, slot="tile"):
        nonlocal packed_ref
        if tensor.dtype == torch.float32:
            if boundary == "gather":
                assert decoded_refs and all(ref() is None for ref in decoded_refs)
            packed_ref = weakref.ref(tensor)
        # Match the collective's separate receive storage, not the aliasing
        # fixture used by tests that do not exercise tensor lifetimes.
        return [tensor.clone()]

    monkeypatch.setattr(executor, "gather_tensors", gather)
    output = executor.execute(torch.zeros(4, 6), Operator(), broadcast_result=False)
    expected = (
        torch.full((2, 2), 5.0)
        if return_view
        else torch.arange(6, dtype=torch.float32).reshape(2, 3).repeat_interleave(2, 0).repeat_interleave(2, 1)
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_execute_dispatches_single_tail_through_exec_many(monkeypatch):
    from tests.helpers.vae_tile_controlled_backend import ControlledBackend, prepare_tiles
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

    executor = DistributedVaeExecutor()
    executor.world_size = 1
    monkeypatch.setattr(executor, "gather_tensors", lambda tensor, slot="tile": [tensor.clone()])
    calls = []

    def forward(packed):
        calls.append(("many", tuple(packed.shape)))
        return packed + 1

    class BatchOperator(E2EOperator):
        runner = VaeTileRunner(
            runner_id="dispatch",
            backend=ControlledBackend(),
            device=torch.device("cpu"),
            execute_fn=forward,
            contract=VaeTileContract("decode", True, False, "none", True, 0),
            limits=VaeTileLimits(batch_size=5),
        )

        def split(self, z):
            tasks, grid = super().split(z[0, 0, 0])
            grid.split_dims = (3, 4)
            for task in tasks:
                task.tensor = task.tensor.reshape(1, 1, 1, 2, 2)
            return tasks, grid

        def exec(self, task):
            calls.append(("single", task.tile_id))
            return task.tensor + 1

        def merge(self, outputs, grid):
            return (
                super().merge({key: value.reshape(2, 2) for key, value in outputs.items()}, grid).reshape(1, 1, 1, 4, 6)
            )

    inputs = torch.arange(24, dtype=torch.float32).reshape(1, 1, 1, 4, 6)
    op = BatchOperator()
    prepare_tiles(op.runner, op.split(inputs)[0])
    calls.clear()
    result = executor.execute(inputs, op, broadcast_result=False)
    assert calls == [("many", (5, 1, 1, 2, 2)), ("many", (1, 1, 1, 2, 2))]
    torch.testing.assert_close(result, inputs + 1)


@pytest.mark.parametrize("distributed", [False, True])
def test_image_tiles_share_dispatch(monkeypatch, distributed):
    from tests.helpers.vae_tile_controlled_backend import ControlledBackend, prepare_tiles
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

    calls = []

    def forward(tensor):
        calls.append(tensor.size(0))
        return tensor + 1

    runner = VaeTileRunner(
        runner_id="image",
        backend=ControlledBackend(),
        device=torch.device("cpu"),
        execute_fn=forward,
        contract=VaeTileContract("decode", True, False, "none", True, 0),
        limits=VaeTileLimits(batch_size=2),
    )
    vae = DummyMixin()
    vae.distributed_executor.world_size = 1
    monkeypatch.setattr(vae.distributed_executor, "gather_tensors", lambda x, slot="tile": [x.clone()])
    monkeypatch.setattr(vae, "is_distributed_enabled", lambda: distributed)
    inputs = torch.arange(3, dtype=torch.float32).reshape(1, 1, 1, 1, 3)

    def split(x):
        return [TileTask(i, (i,), tile) for i, tile in enumerate(x.split(1, dim=4))], GridSpec((4,), (3,))

    def merge(outputs, grid):
        return torch.cat([outputs[(i,)] for i in range(grid.grid_shape[0])], dim=4)

    prepare_tiles(runner, split(inputs)[0])
    vae.attach_vae_tile_runner(runner)
    vae.tile_split = split
    vae.tile_exec = lambda _: pytest.fail("packed input reached native exec")
    vae.tile_merge = merge
    result = vae.execute_tiled_decode(inputs, lambda _: pytest.fail("native fallback"))
    assert calls == [2, 1]
    torch.testing.assert_close(result, inputs + 1)


@pytest.mark.parametrize("batched", [False, True])
def test_hunyuan_packs_only_the_final_frame_for_image_decode(monkeypatch, batched):
    from tests.helpers.vae_tile_controlled_backend import ControlledBackend, prepare_tiles
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import DistributedAutoencoderKLHunyuan
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

    class ImageVAE(DistributedAutoencoderKLHunyuan):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.init_distributed()
            self.set_parallel_size(2)
            self.use_spatial_tiling = True
            self.use_temporal_tiling = True
            self.use_slicing = False
            self.tile_latent_min_size = self.tile_sample_min_size = 8
            self.tile_latent_min_tsize = 4
            self.tile_sample_min_tsize = 16
            self.tile_overlap_factor = 0.25

        @property
        def dtype(self):
            return torch.float32

        def decoder(self, x):
            return x.repeat_interleave(4, dim=2) + torch.arange(4).repeat(x.size(2)).view(1, 1, -1, 1, 1)

    vae = ImageVAE()
    executor = vae.distributed_executor
    executor.world_size = 1
    packed_frames = []

    def gather(tensor):
        if tensor.ndim == 6:
            packed_frames.append(tensor.shape[3])
        return [tensor]

    monkeypatch.setattr(executor, "gather_tensors", gather)
    z = torch.arange(196, dtype=torch.float32).reshape(1, 1, 1, 14, 14)
    if batched:
        runner = VaeTileRunner(
            runner_id="hunyuan-image3",
            backend=ControlledBackend(),
            device=torch.device("cpu"),
            execute_fn=vae.decoder,
            contract=VaeTileContract("decode", True, False, "none", True, 0),
            limits=VaeTileLimits(batch_size=2),
        )
        prepare_tiles(runner, vae.tile_split(z)[0])
        vae.attach_vae_tile_runner(runner)

    full = vae.spatial_tiled_decode(z)
    image = vae.decode(z, return_dict=False)[0]
    torch.testing.assert_close(full, vae.decoder(z), rtol=0, atol=0)
    torch.testing.assert_close(image, full[:, :, -1:], rtol=0, atol=0)
    assert packed_frames == [4, 1]

    video = z.expand(-1, -1, 7, -1, -1)
    torch.testing.assert_close(vae.decode(video, return_dict=False)[0], vae.decoder(video), rtol=0, atol=0)
    assert packed_frames[2:] == [16, 16, 4]
