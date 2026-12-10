# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``wino`` fast path under ``vae_parallel_mode: spatial_shard_*``: WinoVae sharded over 2 and 4 GPUs.

The sharded decode and encode must sit as close to the fp32 diffusers reference as the single-GPU WinoVae and show
no error spike at the rank boundaries. Random weights on a small Cosmos3-shaped config; the latent / pixel sizes
cover equal and unequal bands, and both halo exchanges (NCCL and direct stores into symmetric memory).
"""

from __future__ import annotations

import copy
import os
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.sharding import shard_extents

CONFIG: dict[str, Any] = dict(
    base_dim=16,
    decoder_base_dim=24,
    z_dim=8,
    dim_mult=[1, 2, 2, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    dropout=0.0,
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    scale_factor_temporal=4,
    scale_factor_spatial=16,
    latents_mean=[0.0] * 8,
    latents_std=[1.0] * 8,
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()


def _check(got: torch.Tensor, single: torch.Tensor, ref32: torch.Tensor, split_dim: str, in_size: int, align: int):
    """Sharded at most 1.25x the single-GPU error against fp32, and no error spike at a rank boundary (different
    conv algorithms and Winograd tile phases change the bf16 rounding, so the two bf16 runs are not bitwise equal)."""
    assert got.shape == single.shape, (got.shape, single.shape)
    rel_single, rel_shard = _rel_l2(single, ref32), _rel_l2(got, ref32)
    assert rel_shard <= 1.25 * rel_single + 1e-3, f"sharded rel_l2={rel_shard:.3e} vs single {rel_single:.3e}"
    axis = 3 if split_dim == "height" else 4
    err = (got.float() - single.float()).abs()
    line = err.mean(dim=tuple(d for d in range(err.dim()) if d != axis))
    n, world = line.shape[0], dist.get_world_size()
    units = shard_extents(in_size, world, align)
    bounds = [sum(units[:r]) * n // in_size for r in range(1, world)]
    seam = max(line[b - 1 : b + 1].max().item() for b in bounds)
    assert seam <= 2.5 * line.median().item() + 1e-4, f"rank-boundary error {seam:.3e} vs median {line.median():.3e}"


def _worker(rank: int, world_size: int, port: int, split_dim: str, halo: str, spatial: bool, op: str, size, results):
    from diffusers.models.autoencoders import AutoencoderKLWan

    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import wino_vae as wino_vae_module
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.sharding import WinoVaeSharding

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.accelerator.set_device_index(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device("cuda", rank))
    try:
        if spatial:
            # This worker only: every eligible conv takes spatial Winograd (the small config is below the
            # production channel thresholds).
            wino_vae_module.WinoVaeCausalConv3d._spatial_selected = lambda *args: True
        torch.manual_seed(0)
        reference = AutoencoderKLWan(**CONFIG).to("cuda").eval()
        fast = copy.deepcopy(reference).to(torch.bfloat16)
        for component in entry.COMPONENTS:
            assert entry.install_wino_vae(fast, component).installed
        model = fast.__dict__[entry._ATTR].model
        gen = torch.Generator().manual_seed(1)
        with torch.inference_mode():
            if op == "decode":
                x = torch.randn(1, CONFIG["z_dim"], 5, *size, generator=gen).to("cuda", torch.bfloat16)
                ref32 = reference.decode(x.float()).sample
                single = model.decode(x, return_dict=False)[0].clone()
                sharding = WinoVaeSharding(model, dist.group.WORLD, split_dim, _halo=halo)
                got = sharding.decode(x)
                align = 1
            else:
                x = (torch.rand(1, 3, 9, *size, generator=gen) * 2 - 1).to("cuda", torch.bfloat16)
                ref32 = reference.encode(x.float()).latent_dist.parameters
                single = model._encode(x).clone()
                sharding = WinoVaeSharding(model, dist.group.WORLD, split_dim, _halo=halo)
                got = sharding.encode(x)
                align = CONFIG["scale_factor_spatial"]
            sharding.release()
        _check(got, single, ref32, split_dim, size[0 if split_dim == "height" else 1], align)
        results[rank] = "ok"
    except BaseException as exc:  # reported to the parent; a spawned worker's traceback is otherwise lost
        results[rank] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dist.destroy_process_group()


def _run(world_size: int, *args) -> None:
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    halo = args[1]
    if halo == "direct" and not all(
        torch.cuda.can_device_access_peer(i, j) for i in range(world_size) for j in range(world_size) if i != j
    ):
        pytest.skip("direct halo exchange needs peer access between the GPUs")
    results = mp.get_context("spawn").Manager().dict()
    mp.spawn(_worker, args=(world_size, _free_port(), *args, results), nprocs=world_size, join=True)
    assert dict(results) == {r: "ok" for r in range(world_size)}, dict(results)


_MARKS = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.nvidia_only]
# Two ranks gate every change (the B200 ready step); four ranks run nightly.
_TWO = pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(
            2, marks=[pytest.mark.core_model, *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=2)]
        )
    ],
)
_FOUR = pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(
            4, marks=[pytest.mark.full_model, *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=4)]
        )
    ],
)


class TestWinoVaeShardedDecode:
    pytestmark = _MARKS

    # Latent 8 x 12 (pixels 128 x 192) divides by two and four along either axis.
    @_TWO
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize(("halo", "spatial"), [("direct", True), ("nccl", True), ("direct", False)])
    def test_two_ranks(self, world_size: int, split_dim: str, halo: str, spatial: bool) -> None:
        _run(world_size, split_dim, halo, spatial, "decode", (8, 12))

    # Four ranks: the inner ranks have two neighbours, so both halo lines travel in one exchange.
    @_FOUR
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize(("halo", "spatial"), [("direct", True), ("direct", False)])
    def test_four_ranks(self, world_size: int, split_dim: str, halo: str, spatial: bool) -> None:
        _run(world_size, split_dim, halo, spatial, "decode", (8, 12))

    # Unequal bands: a 9 x 13 latent over four ranks is 3/2/2/2 rows or 4/3/3/3 columns.
    @_FOUR
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize(("halo", "spatial"), [("direct", True), ("nccl", True), ("direct", False)])
    def test_four_ranks_uneven(self, world_size: int, split_dim: str, halo: str, spatial: bool) -> None:
        _run(world_size, split_dim, halo, spatial, "decode", (9, 13))


class TestWinoVaeShardedEncode:
    pytestmark = _MARKS

    @_TWO
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    @pytest.mark.parametrize(("halo", "spatial"), [("direct", True), ("direct", False)])
    def test_two_ranks(self, world_size: int, split_dim: str, halo: str, spatial: bool) -> None:
        _run(world_size, split_dim, halo, spatial, "encode", (128, 192))

    # Unequal bands in 16-pixel units: 144 x 208 pixels is 9 x 13 units over four ranks.
    @_FOUR
    @pytest.mark.parametrize("split_dim", ["height", "width"])
    def test_four_ranks_uneven(self, world_size: int, split_dim: str) -> None:
        _run(world_size, split_dim, "direct", True, "encode", (144, 208))


def _vae_worker(rank: int, world_size: int, port: int, split_dim: str, results) -> None:
    """``DistributedAutoencoderKLWan`` under ``spatial_shard_*`` with ``wino`` installed through the registry:
    decode and encode go through the sharded WinoVae, a batch of two included; decode lands on rank 0 only (the
    spatial-shard contract). Releasing the caches (worker sleep) frees the symmetric-memory buffers and the next encode
    allocates them again. A latent narrower than the group then takes the reference spatial-shard decode, which
    patches the decoder: WinoVae lets go of it and the encoder stays on WinoVae."""
    from vllm_omni.diffusion import vae_fast_path as vfp
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import sharding as sharding_module
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.platforms import current_omni_platform

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.accelerator.set_device_index(rank)
    init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, backend="nccl")
    initialize_model_parallel(sequence_parallel_size=world_size, ulysses_degree=world_size, backend="nccl")
    try:
        torch.manual_seed(0)
        reference = DistributedAutoencoderKLWan(**CONFIG).to("cuda").eval()
        vae = copy.deepcopy(reference).to(torch.bfloat16)
        vae.init_distributed()
        vae.set_parallel_size(world_size, mode=f"spatial_shard_{split_dim}")
        pipeline = torch.nn.Module()
        pipeline.vae = vae
        vfp.apply_vae_fast_paths(
            pipeline,
            OmniDiffusionConfig(vae_fast_path="wino", vae_encode_fast_path="wino"),
            platform=current_omni_platform,
        )
        assert entry.is_wino_installed(vae, "decoder") and entry.is_wino_installed(vae, "encoder")
        sharded_calls = []
        for name in ("decode", "encode"):
            original = getattr(sharding_module.WinoVaeSharding, name)

            def counted(self, x, *args, _original=original, _name=name, **kwargs):
                sharded_calls.append(_name)
                return _original(self, x, *args, **kwargs)

            setattr(sharding_module.WinoVaeSharding, name, counted)
        gen = torch.Generator().manual_seed(1)
        latents = torch.randn(2, CONFIG["z_dim"], 5, 8, 12, generator=gen).to("cuda", torch.bfloat16)
        pixels = (torch.rand(1, 3, 9, 128, 192, generator=gen) * 2 - 1).to("cuda", torch.bfloat16)
        narrow = torch.randn(1, CONFIG["z_dim"], 2, 1, 1, generator=gen).to("cuda", torch.bfloat16)
        with torch.inference_mode():
            video = vae.decode(latents).sample
            vae.encode(pixels)
            # What a worker sleep does: every buffer, symmetric memory included, freed; the next call rebuilds them.
            vfp.release_vae_fast_path_caches(pipeline)
            shard = vae.__dict__[entry._ATTR].sharding.shard
            assert not shard._rings and not shard._retired and not shard._buffers
            mean = vae.encode(pixels).latent_dist.mode()
            ref_video = reference.decode(latents.float()).sample
            ref_mean = reference.encode(pixels.float()).latent_dist.mode()
            assert sharded_calls == ["decode", "encode", "encode"], sharded_calls
            # A batch of two on every rank: the gathered posterior parameters are one channels-last batch (the
            # mean is a channel-half view of them, so the layout is checked on the parameters) and each sample's
            # mean is the single-sample encode's.
            params = vae._encode(torch.cat([pixels, pixels]))
            assert params.shape[0] == 2 and params.is_contiguous(memory_format=torch.channels_last_3d)
            for sample in params.split(1):
                pair_mean = sample.chunk(2, dim=1)[0]
                assert _rel_l2(pair_mean, mean) < 1e-3, _rel_l2(pair_mean, mean)
            # Narrower than the group on both axes: the reference spatial-shard decode patches the decoder.
            vae.decode(narrow)
            assert not entry.is_wino_installed(vae, "decoder") and entry.is_wino_installed(vae, "encoder")
            assert entry._ATTR in vae.__dict__ and vae.__dict__[entry._ATTR].model.decoder is None
            vae.decode(latents[:1])
            vae.encode(pixels)
        assert sharded_calls == ["decode", "encode", "encode", "encode", "encode"], sharded_calls
        if rank == 0:
            assert _rel_l2(video, ref_video) < 2e-2, _rel_l2(video, ref_video)
        else:
            assert video.numel() == 0, video.shape
        assert _rel_l2(mean, ref_mean) < 2e-2, _rel_l2(mean, ref_mean)
        results[rank] = "ok"
    except BaseException as exc:
        results[rank] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.nvidia_only
@pytest.mark.parametrize(
    "world_size", [pytest.param(2, marks=hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=2))]
)
@pytest.mark.parametrize("split_dim", ["height", "width"])
def test_distributed_wan_vae_routes_spatial_shard_to_wino(world_size: int, split_dim: str) -> None:
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    results = mp.get_context("spawn").Manager().dict()
    mp.spawn(_vae_worker, args=(world_size, _free_port(), split_dim, results), nprocs=world_size, join=True)
    assert dict(results) == {r: "ok" for r in range(world_size)}, dict(results)


def _graph_worker(rank: int, world_size: int, port: int, split_dim: str, results) -> None:
    """A CUDA graph of the sharded decode and of the sharded encode, captured on every rank through
    ``DistributedAutoencoderKLWan`` with ``wino`` installed through the registry: the capture goes through the sharded
    WinoVae, and a replay on new input gives the eager call's bytes. A call that has not run yet is refused inside
    a capture on every rank, and runs afterwards."""
    from vllm_omni.diffusion import vae_fast_path as vfp
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import sharding as sharding_module
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae_shard import all_ranks_agree
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.platforms import current_omni_platform

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.accelerator.set_device_index(rank)
    init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, backend="nccl")
    initialize_model_parallel(sequence_parallel_size=world_size, ulysses_degree=world_size, backend="nccl")
    try:
        torch.manual_seed(0)
        vae = DistributedAutoencoderKLWan(**CONFIG).to("cuda", torch.bfloat16).eval()
        vae.init_distributed()
        vae.set_parallel_size(world_size, mode=f"spatial_shard_{split_dim}")
        pipeline = torch.nn.Module()
        pipeline.vae = vae
        vfp.apply_vae_fast_paths(
            pipeline,
            OmniDiffusionConfig(vae_fast_path="wino", vae_encode_fast_path="wino"),
            platform=current_omni_platform,
        )
        sharded_calls = []
        for name in ("decode", "encode"):
            original = getattr(sharding_module.WinoVaeSharding, name)

            def counted(self, x, *args, _original=original, _name=name, **kwargs):
                sharded_calls.append(_name)
                return _original(self, x, *args, **kwargs)

            setattr(sharding_module.WinoVaeSharding, name, counted)
        gen = torch.Generator().manual_seed(1)
        latents = torch.randn(2, 1, CONFIG["z_dim"], 5, 8, 12, generator=gen).to("cuda", torch.bfloat16)
        pixels = (torch.rand(2, 1, 3, 9, 128, 192, generator=gen) * 2 - 1).to("cuda", torch.bfloat16)
        cases = (
            ("decode", latents, lambda x: vae.decode(x).sample),
            ("encode", pixels, lambda x: vae.encode(x).latent_dist.mode()),
        )
        with torch.inference_mode():
            for name, inputs, call in cases:
                x = inputs[0].clone()
                with pytest.raises(RuntimeError, match="only after it has run once"):
                    with torch.cuda.graph(torch.cuda.CUDAGraph()):
                        call(x)
                torch.accelerator.synchronize()
                expected = []
                for source in inputs:
                    x.copy_(source)
                    expected.append(call(x).clone())
                graph = torch.cuda.CUDAGraph()
                failure: BaseException | None = None
                out = None
                try:
                    with torch.cuda.graph(graph):
                        out = call(x)
                except RuntimeError as exc:
                    failure = exc
                # A capture records the collectives without running them: the ranks agree it succeeded on every
                # rank before any of them replays.
                assert all_ranks_agree(failure is None, dist.group.WORLD), f"{name}: {failure}"
                for source, want in zip(inputs, expected):
                    x.copy_(source)
                    graph.replay()
                    assert torch.equal(out, want), f"{name}: a replay differs from the eager call"
                del graph, out
        # Per operation: two eager calls and the capture. The refused captures stop before the sharded call: the
        # decode's when the sharded WinoVae is first built, the encode's at its new input shape.
        assert sharded_calls == ["decode"] * 3 + ["encode"] * 4, sharded_calls
        results[rank] = "ok"
    except BaseException as exc:
        results[rank] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.nvidia_only
@pytest.mark.parametrize(
    "world_size", [pytest.param(2, marks=hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=2))]
)
@pytest.mark.parametrize("split_dim", ["height", "width"])
def test_sharded_wino_replays_from_a_cuda_graph(world_size: int, split_dim: str) -> None:
    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    results = mp.get_context("spawn").Manager().dict()
    mp.spawn(_graph_worker, args=(world_size, _free_port(), split_dim, results), nprocs=world_size, join=True)
    assert dict(results) == {r: "ok" for r in range(world_size)}, dict(results)


@pytest.mark.core_model
@pytest.mark.cpu
def test_shard_extents() -> None:
    assert shard_extents(80, 8) == [10] * 8
    assert shard_extents(52, 8) == [7, 7, 7, 7, 6, 6, 6, 6]
    assert shard_extents(13, 4) == [4, 3, 3, 3]
    assert shard_extents(208, 4, align=16) == [64, 48, 48, 48]
    with pytest.raises(ValueError):
        shard_extents(200, 4, align=16)  # not a multiple of the unit
    with pytest.raises(ValueError):
        shard_extents(48, 4, align=16)  # fewer units than ranks


class _FailingTorch:
    """``torch`` for one module, except that ``function`` (``empty`` / ``cat``) runs out of memory on the calls
    ``fails`` picks."""

    def __init__(self, function: str, fails) -> None:
        self._function, self._fails = function, fails

    def __getattr__(self, name: str):
        real = getattr(torch, name)
        if name != self._function:
            return real

        def call(*args, **kwargs):
            if self._fails(args, kwargs):
                raise torch.OutOfMemoryError("injected: out of memory on this rank")
            return real(*args, **kwargs)

        return call


def _allocation_failure_after_probe(rank: int, world_size: int, failure: str) -> None:
    """One rank runs out of memory after the symmetric-memory probe succeeded, on storage only it allocates before a
    collective: every rank raises at that point (none waits inside the collective), and the next call runs."""
    from diffusers.models.autoencoders import AutoencoderKLWan

    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry, wino_vae_shard
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import sharding as sharding_module
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import wino_vae as wino_vae_module
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.sharding import WinoVaeSharding

    torch.manual_seed(0)
    fast = AutoencoderKLWan(**CONFIG).to("cuda", torch.bfloat16).eval()
    assert entry.install_wino_vae(fast, "decoder").installed
    model = fast.__dict__[entry._ATTR].model
    halo = "nccl" if failure == "halo lines" else "direct"
    sharding = WinoVaeSharding(model, dist.group.WORLD, "height", _halo=halo)
    assert sharding.shard.direct == (halo == "direct")
    shard = sharding.shard
    gen = torch.Generator().manual_seed(1)
    batch = 2 if failure in ("batched result", "final cat") else 1
    # The attention joins assemble unequal bands: 9 latent rows over two ranks are 5 and 4.
    height = 9 if failure in ("attention join", "eager attention join") else 8
    latents = torch.randn(batch, CONFIG["z_dim"], 5, height, 12, generator=gen).to("cuda", torch.bfloat16)
    # Which rank fails: rank 0 for what only the destination allocates, rank 1 for what every rank allocates.
    failing = 0 if failure in ("gather storage", "batched result", "final cat") else 1
    # A rank-1 failure at a join after the collective: rank 0 raises at the vote, rank 1 at the failed allocation.
    symm_empty, module_torch = wino_vae_shard.symm.empty, sharding_module.torch
    attention = wino_vae_module.WinoVaeAttentionBlock
    model_torch, attention_forward = wino_vae_module.torch, attention.forward
    if failure == "eager attention join":
        # Every rank: the attention takes its eager gathered path (as for a batch or an unsupported width).
        attention.forward = lambda self, x: self._forward_gathered(wino_vae_module.materialize(x))
    if rank == failing:
        if failure == "frame buffer":

            def no_memory(*args, **kwargs):
                raise torch.OutOfMemoryError("injected: out of memory on this rank")

            wino_vae_shard.symm.empty = no_memory
        elif failure == "gather storage":  # the [ranks, N, T, H, W, C] slots only the destination allocates
            sharding_module.torch = _FailingTorch("empty", lambda args, kwargs: len(args) == 1 and len(args[0]) == 6)
        elif failure == "batched result":  # the [batch, ...] result only the destination allocates
            sharding_module.torch = _FailingTorch("empty", lambda args, kwargs: "memory_format" in kwargs)
        elif failure == "final cat":  # the joined video of the first sample, before the second one's collectives
            sharding_module.torch = _FailingTorch("cat", lambda args, kwargs: True)
        elif failure == "eager attention join":  # the joined frame, inside the eager attention gather only
            inside = []
            gathered = wino_vae_module.WinoVaeAttentionBlock._forward_gathered

            def marked(self, x):
                inside.append(1)
                try:
                    return gathered(self, x)
                finally:
                    inside.pop()

            wino_vae_module.WinoVaeAttentionBlock._forward_gathered = marked
            wino_vae_module.torch = _FailingTorch(
                "empty", lambda args, kwargs: bool(inside) and "memory_format" in kwargs
            )
        else:  # the attention's row-gather staging or joined rows, or the NCCL border-line buffers
            roles = {
                "attention staging": ("gather_in", "gather_out"),
                "attention join": ("gather_rows",),
                "halo lines": ("recv_left", "recv_right"),
            }[failure]
            buffer = shard._buffer

            def failing_buffer(role, like, shape=None):
                if role in roles:
                    raise torch.OutOfMemoryError("injected: out of memory on this rank")
                return buffer(role, like, shape)

            shard._buffer = failing_buffer
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="this rank" if rank == failing else "another rank"):
            sharding.decode(latents, dst=0)
        wino_vae_shard.symm.empty, sharding_module.torch = symm_empty, module_torch
        wino_vae_module.torch = model_torch
        if failure == "eager attention join" and rank == failing:
            wino_vae_module.WinoVaeAttentionBlock._forward_gathered = gathered
        shard.__dict__.pop("_buffer", None)
        video = sharding.decode(latents, dst=0)
    attention.forward = attention_forward
    assert video.shape[0] == batch if rank == 0 else video.numel() == 0, video.shape
    sharding.release()


def _rank_local_failure_worker(rank: int, world_size: int, port: int, failure: str, results) -> None:
    """Rank 1 alone cannot run part of WinoVae. ``compile``: its kernels fail the load-time compile check, so it
    would keep the reference spatial-shard decode while rank 0 entered WinoVae's halo exchange; every rank must
    decline instead and the decode still run. ``symmetric memory``: its symmetric allocation fails before the
    rendezvous; every rank must fall back to NCCL (``auto``) or refuse together (``direct``). The others: an
    allocation fails after the probe (:func:`_allocation_failure_after_probe`)."""
    from vllm_omni.diffusion import vae_fast_path as vfp
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry, wino_vae_shard
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.platforms import current_omni_platform

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.accelerator.set_device_index(rank)
    init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, backend="nccl")
    initialize_model_parallel(sequence_parallel_size=world_size, ulysses_degree=world_size, backend="nccl")
    try:
        if failure == "compile":
            if rank == 1:
                entry._compile_probe = lambda device: "the CuTe DSL kernels failed to compile: injected"
            torch.manual_seed(0)
            reference = DistributedAutoencoderKLWan(**CONFIG).to("cuda").eval()
            vae = copy.deepcopy(reference).to(torch.bfloat16)
            vae.init_distributed()
            vae.set_parallel_size(world_size, mode="spatial_shard_height")
            pipeline = torch.nn.Module()
            pipeline.vae = vae
            vfp.apply_vae_fast_paths(
                pipeline,
                OmniDiffusionConfig(vae_fast_path="wino", vae_encode_fast_path="wino"),
                platform=current_omni_platform,
            )
            assert not entry.is_wino_installed(vae, "decoder") and not entry.is_wino_installed(vae, "encoder")
            gen = torch.Generator().manual_seed(1)
            latents = torch.randn(1, CONFIG["z_dim"], 2, 8, 12, generator=gen).to("cuda", torch.bfloat16)
            with torch.inference_mode():
                video = vae.decode(latents).sample
                ref_video = reference.decode(latents.float()).sample
            if rank == 0:
                assert _rel_l2(video, ref_video) < 2e-2, _rel_l2(video, ref_video)
        elif failure != "symmetric memory":
            _allocation_failure_after_probe(rank, world_size, failure)
        else:
            if rank == 1:

                def no_symmetric_memory(*args, **kwargs):
                    raise RuntimeError("injected: no symmetric memory on this rank")

                wino_vae_shard.symm.empty = no_symmetric_memory
            group = dist.group.WORLD
            assert not wino_vae_shard.Shard(rank, world_size, "h", group, halo="auto").direct
            with pytest.raises(RuntimeError, match="this rank" if rank == 1 else "another rank"):
                wino_vae_shard.Shard(rank, world_size, "h", group, halo="direct")
        results[rank] = "ok"
    except BaseException as exc:
        results[rank] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.diffusion
@pytest.mark.parallel
@pytest.mark.nvidia_only
@pytest.mark.parametrize(
    "world_size", [pytest.param(2, marks=hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=2))]
)
@pytest.mark.parametrize(
    "failure",
    [
        "compile",
        "symmetric memory",
        "frame buffer",
        "gather storage",
        "batched result",
        "final cat",
        "attention staging",
        "attention join",
        "eager attention join",
        "halo lines",
    ],
)
def test_a_rank_local_failure_keeps_the_ranks_together(world_size: int, failure: str) -> None:
    """Bounded: ranks that took different collectives would wait on each other forever."""
    import time

    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    results = mp.get_context("spawn").Manager().dict()
    ctx = mp.spawn(
        _rank_local_failure_worker,
        args=(world_size, _free_port(), failure, results),
        nprocs=world_size,
        join=False,
    )
    deadline = time.monotonic() + 300
    while not ctx.join(timeout=5):
        if time.monotonic() > deadline:
            for proc in ctx.processes:
                proc.kill()
            pytest.fail(f"the ranks did not finish within 300 s: {dict(results)}")
    assert dict(results) == {r: "ok" for r in range(world_size)}, dict(results)
