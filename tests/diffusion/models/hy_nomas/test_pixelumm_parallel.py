# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import default_unquantized_gemm

from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.hy_nomas import decoder as decoder_module
from vllm_omni.diffusion.models.hy_nomas.decoder import PixelUMMDecoder

pytestmark = [pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


class TinyDecoder(nn.Module):
    local_attention_tile = 0

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(1, 1, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.125), requires_grad=False)
        self.calls = 0
        self.fail = False

    def forward(self, latent, noise):
        self.calls += 1
        if self.fail:
            raise RuntimeError("injected window failure")
        pixels = latent[:, :1].repeat(1, 3, 1, 1, 1)
        pixels = pixels.repeat_interleave(4, 2).repeat_interleave(32, 3).repeat_interleave(32, 4)
        return pixels * self.scale + noise * 0.01


def make_decoder(*, spatial_tile=0, spatial_overlap=32, temporal_overlap=2, num_steps=1, actual_model=False):
    def create():
        return PixelUMMDecoder(
            hidden_size=16,
            intermediate_size=32,
            num_layers=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            local_attention_tile_pixels=0,
            seed=7,
            num_steps=num_steps,
            temporal_window_latents=4,
            temporal_overlap_latents=temporal_overlap,
            decoder_tile_pixels=spatial_tile,
            decoder_tile_overlap_pixels=spatial_overlap if spatial_tile else 0,
        ).eval()

    if actual_model:
        model = create()
        generator = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.01)
    else:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(decoder_module, "PixelUMMDecoderModel", lambda *args, **kwargs: TinyDecoder())
            model = create()
    return model


def run_stream(model, chunks):
    session = model.create_streaming_decode_session()
    output, positions = [], []
    for index, latent in enumerate(chunks):
        session.final_segment = index == len(chunks) - 1
        count = latent.shape[2] * 4 - (index % 3)
        output.append(session.push(latent, pixel_frames=count))
        positions.append(session.committed_pixel_frames)
    output.append(session.finish())
    positions.append(session.committed_pixel_frames)
    assert session.finished and session.buffer.numel() == 0 and session.pending is None
    assert not session.push_latent_frames and not session.push_pixel_frames
    return output, positions


def assert_output_matches(rank, actual, expected):
    if rank == 0:
        assert len(actual) == len(expected)
        for part, baseline in zip(actual, expected):
            torch.testing.assert_close(part, baseline, rtol=0, atol=0)
    else:
        assert all(part.numel() == 0 for part in actual)


def expect_collective_error(call, match):
    with pytest.raises((RuntimeError, ValueError), match=match):
        call()
    dist.barrier()


def fail_window_noise(*args, **kwargs):
    raise RuntimeError("injected window preparation failure")


def fail_halo_plan(*args, **kwargs):
    raise torch.OutOfMemoryError("injected halo plan failure")


def fail_pixel_buffers(patch):
    """Fail only the RGB receive buffers; other allocations keep working."""
    original_empty = torch.empty

    def empty(*args, **kwargs):
        shape = args[0]
        if isinstance(shape, tuple) and len(shape) == 5 and shape[1] == 3:
            raise torch.OutOfMemoryError("injected receive buffer failure")
        return original_empty(*args, **kwargs)

    patch.setattr(torch, "empty", empty)


def check_fast_path_failures(rank, world_size):
    """Without input validation, one rank's failure in any push or finish stage must reach every rank."""
    model = make_decoder()
    model.configure_distributed_decode(dist.group.WORLD, validate_inputs=False)
    latent = torch.randn(1, 32, 2 * world_size + 4, 1, 1)
    last_rank = world_size - 1

    session = model.create_streaming_decode_session()
    with pytest.MonkeyPatch.context() as patch:
        if rank == 0:
            fail_pixel_buffers(patch)
        expect_collective_error(lambda: session.push(latent), "injected receive buffer failure|another decode rank")

    # With two more latent frames the peers decode a window; with one they only reach the end of push().
    for frames in (2, 1):
        session = model.create_streaming_decode_session()
        session.final_segment = False
        session.push(latent)
        if rank == last_rank:
            session.buffer = session.buffer[..., :0]
        expect_collective_error(
            lambda: session.push(latent[:, :, :frames]), "Sizes of tensors must match|another decode rank"
        )

    # The peers have no window left to decode when the output rank fails to commit.
    session = model.create_streaming_decode_session()
    if rank == 0:

        def fail_commit(*args):
            raise RuntimeError("injected commit failure")

        session._commit_until = fail_commit
    expect_collective_error(lambda: session.push(latent), "injected commit failure|another decode rank")

    session = model.create_streaming_decode_session()
    session.push(latent)
    if rank == 0:
        session.pending = None
    expect_collective_error(session.finish, "missing pending|another decode rank")

    expect_collective_error(
        lambda: model.decode(latent, pixel_frames=0 if rank == 0 else None),
        "pixel_frames must be positive|another decode rank",
    )

    expected, positions = run_stream(make_decoder(), [latent])
    actual, actual_positions = run_stream(model, [latent])
    assert_output_matches(rank, actual, expected)
    assert actual_positions == positions


def _window_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        torch.set_num_threads(1)
        torch.manual_seed(13)
        chunks = [torch.randn(1, 32, count, 1, 1) for count in (1, 3, 2 * world_size + 3, 2)]
        baseline = make_decoder()
        expected, positions = run_stream(baseline, chunks)
        parallel = make_decoder()
        parallel.configure_distributed_decode(dist.group.WORLD)
        actual, actual_positions = run_stream(parallel, chunks)
        assert_output_matches(rank, actual, expected)
        assert actual_positions == positions
        local_calls = torch.tensor([parallel.decoder.calls], dtype=torch.int64)
        all_calls = [torch.empty_like(local_calls) for _ in range(world_size)]
        dist.all_gather(all_calls, local_calls)
        assert all(value.item() > 0 for value in all_calls)
        assert sum(value.item() for value in all_calls) == baseline.decoder.calls

        # Fast-path mode (validate_inputs=False) must stay bit-exact and skip redundant checks.
        fast_parallel = make_decoder()
        fast_parallel.configure_distributed_decode(dist.group.WORLD, validate_inputs=False)
        fast_actual, fast_positions = run_stream(fast_parallel, chunks)
        assert_output_matches(rank, fast_actual, expected)
        assert fast_positions == positions
        fast_parallel.decoder.fail = rank == world_size - 1
        fast_session = fast_parallel.create_streaming_decode_session()
        expect_collective_error(lambda: fast_session.push(chunks[2]), "injected window failure|another decode rank")
        fast_parallel.decoder.fail = False
        # Window inputs are prepared inside the synchronized guard, so a rank-local preparation failure must
        # also reach every rank in fast-path mode instead of stranding peers in the next collective.
        if rank == world_size - 1:
            fast_parallel._make_noise = fail_window_noise
        fast_session = fast_parallel.create_streaming_decode_session()
        expect_collective_error(
            lambda: fast_session.push(chunks[2]), "injected window preparation failure|another decode rank"
        )
        if rank == world_size - 1:
            del fast_parallel._make_noise
        fast_actual, fast_positions = run_stream(fast_parallel, chunks)
        assert_output_matches(rank, fast_actual, expected)
        check_fast_path_failures(rank, world_size)

        for steps in (1, 2):
            baseline = make_decoder(num_steps=steps)
            parallel = make_decoder(num_steps=steps)
            parallel.configure_distributed_decode(dist.group.WORLD)
            latent = torch.randn(1, 32, 9, 1, 1)
            expected = baseline.decode(latent, pixel_frames=33).sample
            actual = parallel.decode(latent, pixel_frames=33).sample
            assert_output_matches(rank, [actual], [expected])

        baseline = make_decoder(spatial_tile=64)
        parallel = make_decoder(spatial_tile=64)
        parallel.configure_distributed_decode(dist.group.WORLD)
        latent = torch.randn(1, 32, 5, 3, 3)
        assert_output_matches(rank, [parallel.decode(latent).sample], [baseline.decode(latent).sample])

        latent = torch.randn(1, 32, 5, 2, 3).transpose(-1, -2)
        assert not latent.is_contiguous()
        assert_output_matches(rank, [parallel.decode(latent).sample], [baseline.decode(latent).sample])

        if world_size == 2:
            config = VllmConfig(device_config=DeviceConfig(device="cpu"))
            with pytest.MonkeyPatch.context() as patch, set_current_vllm_config(config):
                patch.setattr(
                    "vllm.model_executor.layers.linear.dispatch_unquantized_gemm",
                    lambda *_args, **_kwargs: default_unquantized_gemm,
                )
                patch.setattr(
                    "vllm_omni.diffusion.attention.selector._cached_get_backend_cls",
                    lambda *_args, **_kwargs: SDPABackend,
                )
                patch.setattr(SDPAImpl, "forward", SDPAImpl.forward_oot)
                init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, backend="gloo")
                initialize_model_parallel(sequence_parallel_size=world_size, ulysses_degree=world_size, backend="gloo")
                try:
                    with set_forward_context(vllm_config=config):
                        baseline = make_decoder(actual_model=True)
                        parallel = make_decoder(actual_model=True)
                        parallel.configure_distributed_decode(dist.group.WORLD)
                        latent = torch.randn(1, 32, 7, 1, 1)
                        assert_output_matches(rank, [parallel.decode(latent).sample], [baseline.decode(latent).sample])
                        expected, positions = run_stream(baseline, [latent[:, :, :3], latent[:, :, 3:]])
                        actual, actual_positions = run_stream(parallel, [latent[:, :, :3], latent[:, :, 3:]])
                        assert_output_matches(rank, actual, expected)
                        assert actual_positions == positions
                finally:
                    destroy_model_parallel()

        latent = torch.randn(1, 32, 2 * world_size + 2, 1, 1)
        parallel = make_decoder()
        parallel.configure_distributed_decode(dist.group.WORLD)
        session = parallel.create_streaming_decode_session()
        parallel.decoder.fail = rank == world_size - 1
        expect_collective_error(lambda: session.push(latent), "injected window failure|another decode rank")
        parallel.decoder.fail = False
        expected, positions = run_stream(make_decoder(), [latent])
        actual, actual_positions = run_stream(parallel, [latent])
        assert_output_matches(rank, actual, expected)
        assert actual_positions == positions

        if world_size > 2:
            # Larger groups already exercised partitioning and non-output rank recovery.
            return

        invalid_stream = make_decoder(num_steps=2 if rank else 1)
        invalid_stream.configure_distributed_decode(dist.group.WORLD)
        expect_collective_error(
            invalid_stream.create_streaming_decode_session, "requires num_steps=1|another decode rank"
        )

        failure_latent = latent
        baseline = make_decoder(spatial_tile=64, spatial_overlap=0, temporal_overlap=0)
        other_owner = make_decoder(spatial_tile=64, spatial_overlap=0, temporal_overlap=0)
        other_owner.configure_distributed_decode(dist.group.WORLD, output_rank=1)
        latent = torch.randn(1, 32, 5, 3, 3)
        generator = torch.Generator().manual_seed((1 << 63) + 17)
        generator_state = generator.get_state().clone()
        expected = baseline.decode(latent, generator=generator, return_dict=False)[0]
        actual = other_owner.decode(latent, generator=generator, return_dict=False)[0]
        assert torch.equal(generator.get_state(), generator_state)
        if rank == 1:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            assert actual.numel() == 0

        expected_session = baseline.create_streaming_decode_session(
            rolling=False, retain_history=True, generator=generator
        )
        actual_session = other_owner.create_streaming_decode_session(
            rolling=False, retain_history=True, generator=generator
        )
        expected_session.final_segment = actual_session.final_segment = False
        for chunk in (latent[:, :, :3], latent[:, :, 3:]):
            expected = expected_session.push(chunk)
            actual = actual_session.push(chunk)
            if rank == 1:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                assert actual.numel() == 0
        expected = expected_session.finish()
        actual = actual_session.finish()
        assert actual_session.committed_pixel_frames == expected_session.committed_pixel_frames
        if rank == 1:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual_session.full_video(), expected_session.full_video(), rtol=0, atol=0)
            torch.testing.assert_close(
                actual_session.slice_pixels(2, 7), expected_session.slice_pixels(2, 7), rtol=0, atol=0
            )
        else:
            assert (
                actual.numel() == actual_session.full_video().numel() == actual_session.slice_pixels(2, 7).numel() == 0
            )

        different_seed = torch.Generator().manual_seed(42 + rank)
        expect_collective_error(lambda: other_owner.decode(latent, generator=different_seed), "identical metadata")
        different_schedule = make_decoder(num_steps=2)
        if rank:
            different_schedule.config = replace(different_schedule.config, denoising_step_list=(0.999, 0.5, 0.4, 0.3))
        different_schedule.configure_distributed_decode(dist.group.WORLD)
        expect_collective_error(lambda: different_schedule.decode(latent), "identical metadata")
        latent = failure_latent

        session = parallel.create_streaming_decode_session()
        invalid = latent[:, :, :0] if rank == world_size - 1 else latent
        expect_collective_error(lambda: session.push(invalid), "non-empty|another decode rank")
        session = parallel.create_streaming_decode_session()
        pixels = latent.shape[2] * 4 - (1 if rank == world_size - 1 else 2)
        expect_collective_error(lambda: session.push(latent, pixel_frames=pixels), "identical metadata")
        session = parallel.create_streaming_decode_session()
        different = latent + (1 if rank == world_size - 1 else 0)
        expect_collective_error(lambda: session.push(different), "identical latent values")
        session = parallel.create_streaming_decode_session()
        session.final_segment = rank != world_size - 1
        expect_collective_error(lambda: session.push(latent), "identical metadata")

        session = parallel.create_streaming_decode_session()
        session.push(latent)
        if rank == 0:
            session.pending = None
        expect_collective_error(session.finish, "missing pending|another decode rank")
        expected, positions = run_stream(make_decoder(), [latent])
        actual, actual_positions = run_stream(parallel, [latent])
        assert_output_matches(rank, actual, expected)
        assert actual_positions == positions

        wrong_owner = make_decoder()
        wrong_owner.configure_distributed_decode(dist.group.WORLD, output_rank=1 if rank == world_size - 1 else 0)
        expect_collective_error(lambda: wrong_owner.decode(latent), "identical metadata")
        wrong_dtype = make_decoder()
        if rank == world_size - 1:
            wrong_dtype.double()
        wrong_dtype.configure_distributed_decode(dist.group.WORLD)
        expect_collective_error(lambda: wrong_dtype.decode(latent), "identical metadata")

        original_forward = parallel.decoder.forward
        if rank == world_size - 1:

            def wrong_shape(*args):
                return original_forward(*args)[..., :-1]

            parallel.decoder.forward = wrong_shape
        expect_collective_error(lambda: parallel.decode(latent), "distributed tensor contract|another decode rank")
        parallel.decoder.forward = original_forward

        original_merge = parallel._merge_tiles
        if rank == 0:

            def fail_merge(*args):
                raise RuntimeError("injected merge failure")

            parallel._merge_tiles = fail_merge
        expect_collective_error(lambda: parallel.decode(latent), "injected merge failure|another decode rank")
        parallel._merge_tiles = original_merge
        assert_output_matches(rank, [parallel.decode(latent).sample], [make_decoder().decode(latent).sample])
    finally:
        dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.parametrize("world_size", [2, 4])
def test_window_parallel_matches_serial_and_recovers(tmp_path, monkeypatch, world_size):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    mp.spawn(_window_worker, args=(world_size, (tmp_path / "rendezvous").as_uri()), nprocs=world_size, join=True)


@pytest.mark.slow
@pytest.mark.parametrize("world_size", [8, 16])
def test_window_parallel_larger_groups(tmp_path, monkeypatch, world_size):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    mp.spawn(_window_worker, args=(world_size, (tmp_path / "rendezvous").as_uri()), nprocs=world_size, join=True)


def _make_local_attn_decoder(*, num_steps=1):
    model = PixelUMMDecoder(
        hidden_size=16,
        intermediate_size=32,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        local_attention_tile_pixels=32,
        seed=7,
        num_steps=num_steps,
        temporal_window_latents=4,
        temporal_overlap_latents=2,
        decoder_tile_pixels=0,
        decoder_tile_overlap_pixels=0,
    ).eval()
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
    return model


def _check_halo_oom(parallel, latent, rank):
    original_empty = torch.empty

    def fail_kv(shape, *args, **kwargs):
        if isinstance(shape, tuple) and len(shape) == 4 and shape[0] == 2:
            raise torch.OutOfMemoryError("injected persistent halo KV OOM")
        return original_empty(shape, *args, **kwargs)

    def unexpected_transfer(*args, **kwargs):
        raise AssertionError("started P2P despite halo preparation failure")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dist, "batch_isend_irecv", unexpected_transfer)
        if rank == 0:
            patch.setattr(torch, "empty", fail_kv)
        message = "injected persistent halo KV OOM" if rank == 0 else "another decode rank"
        expect_collective_error(lambda: parallel.decode(latent), message)

    with pytest.MonkeyPatch.context() as patch:

        def failing_mlp(*args, **kwargs):
            patch.setattr(torch, "empty", fail_kv)
            patch.setattr(torch, "zeros", fail_allocation)
            raise torch.OutOfMemoryError("injected first layer OOM")

        def fail_allocation(*args, **kwargs):
            raise torch.OutOfMemoryError("unexpected allocation during recovery")

        if rank == dist.get_world_size() - 1:
            patch.setattr(parallel.decoder.layers[0].mlp, "forward", failing_mlp)
            message = "injected first layer OOM"
        else:
            message = "another decode rank"
        expect_collective_error(lambda: parallel.decode(latent), message)


def _halo_and_hybrid_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        torch.set_num_threads(1)
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as patch, set_current_vllm_config(config):
            patch.setattr(
                "vllm.model_executor.layers.linear.dispatch_unquantized_gemm",
                lambda *_args, **_kwargs: default_unquantized_gemm,
            )
            patch.setattr(
                "vllm_omni.diffusion.attention.selector._cached_get_backend_cls",
                lambda *_args, **_kwargs: SDPABackend,
            )
            patch.setattr(SDPAImpl, "forward", SDPAImpl.forward_oot)
            init_distributed_environment(world_size=world_size, rank=rank, local_rank=rank, backend="gloo")
            initialize_model_parallel(sequence_parallel_size=world_size, ulysses_degree=world_size, backend="gloo")
            try:
                with set_forward_context(vllm_config=config):
                    torch.manual_seed(23)
                    # 4x6 latent cells -> 8x12 tokens -> 4x6 local-attention tiles (tile=2 tokens).
                    latent = torch.randn(1, 32, 8, 4, 6)
                    baseline = _make_local_attn_decoder(num_steps=1)
                    expected_offline = baseline.decode(latent).sample
                    expected_stream, expected_positions = run_stream(baseline, [latent[:, :, :5], latent[:, :, 5:]])

                    halo_calls = {"halo": 0, "hybrid": 0}
                    for mode in ("halo", "hybrid"):
                        parallel = _make_local_attn_decoder(num_steps=1)
                        parallel.configure_distributed_decode(dist.group.WORLD, mode=mode, validate_inputs=False)
                        forward_halo = parallel.decoder.forward_halo

                        def counted_forward_halo(*args, _mode=mode, _forward=forward_halo, **kwargs):
                            halo_calls[_mode] += 1
                            return _forward(*args, **kwargs)

                        parallel.decoder.forward_halo = counted_forward_halo
                        actual_offline = parallel.decode(latent).sample
                        if rank == 0:
                            torch.testing.assert_close(actual_offline, expected_offline, rtol=1e-5, atol=1e-5)
                        else:
                            assert actual_offline.numel() == 0

                        actual_stream, actual_positions = run_stream(parallel, [latent[:, :, :5], latent[:, :, 5:]])
                        assert actual_positions == expected_positions
                        if rank == 0:
                            for part, ref in zip(actual_stream, expected_stream):
                                torch.testing.assert_close(part, ref, rtol=1e-5, atol=1e-5)
                        else:
                            assert all(part.numel() == 0 for part in actual_stream)
                        assert halo_calls[mode] > 0

                        _check_halo_oom(parallel, latent[:, :, :4], rank)

                        # A rank-local failure while preparing window inputs must surface on every
                        # rank, whether the window runs as a halo task or a hybrid window round.
                        if rank == world_size - 1:
                            parallel._make_noise = fail_window_noise
                        expect_collective_error(
                            lambda: parallel.decode(latent), "injected window preparation failure|another decode rank"
                        )
                        if rank == world_size - 1:
                            del parallel._make_noise

                        # A merge failure on the output rank must not strand peers in
                        # the next window or halo collective.
                        def failing_merge(*args, **kwargs):
                            raise RuntimeError("injected merge failure")

                        if rank == 0:
                            parallel._merge_tiles = failing_merge
                        expect_collective_error(
                            lambda: parallel.decode(latent), "injected merge failure|another decode rank"
                        )
                        if rank == 0:
                            del parallel._merge_tiles

                        # Failures before any halo transfer must also stop the peers first.
                        with pytest.MonkeyPatch.context() as failure_patch:
                            parallel.decoder._halo_plan_cache.clear()
                            if rank == world_size - 1:
                                failure_patch.setattr(decoder_module, "plan_halo_local_attention", fail_halo_plan)
                            expect_collective_error(
                                lambda: parallel.decode(latent), "injected halo plan failure|another decode rank"
                            )
                        with pytest.MonkeyPatch.context() as failure_patch:
                            if rank == 0:
                                fail_pixel_buffers(failure_patch)
                            expect_collective_error(
                                lambda: parallel.decode(latent), "injected receive buffer failure|another decode rank"
                            )

                        # The group stays usable after these failures.
                        recovered = parallel.decode(latent).sample
                        if rank == 0:
                            torch.testing.assert_close(recovered, expected_offline, rtol=1e-5, atol=1e-5)
            finally:
                destroy_model_parallel()
    finally:
        dist.destroy_process_group()


@pytest.mark.core_model
@pytest.mark.parametrize("world_size", [2, 4])
def test_halo_and_hybrid_parallel_matches_serial(tmp_path, monkeypatch, world_size):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    mp.spawn(
        _halo_and_hybrid_worker,
        args=(world_size, (tmp_path / "halo-rendezvous").as_uri()),
        nprocs=world_size,
        join=True,
    )
