# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import socket
from collections.abc import Callable
from datetime import timedelta

import pytest
import torch

from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import CellAdapter
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    Cell,
    CellSchedule,
    Inflight,
    Ordering,
    build_cell_plan,
    build_same_step_bootstrap,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import (
    ARDiffusionNoisyKVSpec,
    NoisyKVCache,
    NoisyKVState,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _PostCallRecorder:
    """Count fixed-shape post activations while delegating to the real one.

    Replaces the previous ``nonlocal fixed_calls`` closure: the count lives on
    this object so the worker can read it after the pipeline returns.
    """

    def __init__(self, original) -> None:
        self.original = original
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.original(*args, **kwargs)


class _SinkAdapter(CellAdapter):
    """Scalar reference adapter for the sink same-step pipeline.

    Its expected inputs/outputs come from the serial rollout the worker computed
    offline, so every per-member value and device is explicit constructor state.
    """

    def __init__(
        self,
        *,
        device,
        inputs: dict,
        outputs: dict,
        blocks: int,
        steps: int,
        fixed_shape: bool,
    ) -> None:
        self.device = device
        self.inputs = inputs
        self.outputs = outputs
        self.blocks = blocks
        self.steps = steps
        self.fixed_shape = fixed_shape
        self.clean_calls = 0
        self.skip_completion = False
        self.completed: dict[int, torch.Tensor] = {}
        self.finished = {"A": self.completed}
        self.clean_latent: torch.Tensor | None = None

    def seed_clean_sink(self, req, latent):
        assert req == "A" and self.clean_latent is None
        self.clean_latent = latent

    def compatibility_key(self, cell):
        return cell

    def activation_spec(self, *, batch, include_hidden):
        if not self.fixed_shape:
            return None
        schema = [("latent", (batch,), torch.float32)]
        if include_hidden:
            schema.append(("hidden_states", (batch,), torch.float32))
        return schema

    def forward(self, batch, members, *, member_inputs):
        del members
        m0 = batch.members[0]
        cell = (m0.chunk, m0.step, m0.block)
        chunk, step, block = cell
        self.clean_calls += int(step == self.steps)
        payload = member_inputs[0] if member_inputs else None
        if (chunk, step, block) == (0, self.steps, 0) and self.clean_latent is not None:
            assert payload is None
            payload = {"latent": self.clean_latent}
            self.clean_latent = None
        if block == 0:
            if step > 0:
                assert payload is not None, "step input must come from the executor or transport"
            value = payload["latent"] if payload is not None else torch.tensor([float(chunk + 1)], device=self.device)
        else:
            assert payload is not None
            value = payload["hidden_states"]
        torch.testing.assert_close(value, torch.tensor([self.inputs[cell]], device=self.device), rtol=1e-5, atol=1e-5)
        context = batch.kv_views[0]
        n = context.seq_len - 1
        table = context.block_table[0, :n].long()
        past = context.key_pool[table].sum() if n else torch.tensor(0.0, device=self.device)
        slot = context.video_slots.long()
        key = value - 3 if context.write_raw_sink_key else value
        context.key_pool[slot] = key.reshape(1, 1, 1)
        context.value_pool[slot] = value.reshape(1, 1, 1)
        result = value + past * 0.01 + 0.1 * (block + 1)
        torch.testing.assert_close(result, torch.tensor([self.outputs[cell]], device=self.device), rtol=1e-5, atol=1e-5)
        current = payload["latent"] if payload is not None else torch.tensor([float(chunk + 1)], device=self.device)
        if block == self.blocks - 1:
            if step < self.steps:
                current = result + 0.5
            if step == self.steps - 1 and not self.skip_completion:
                self.completed[chunk] = current
            return {"latent": current}
        return {"latent": current, "hidden_states": result}

    def pack_activation(self, output):
        return output


def _transfer_worker(rank: int, chunk_tokens: int, init_method: str, device_kind: str, mode: str) -> None:
    backend = "nccl" if device_kind == "cuda" else "gloo"
    if device_kind == "cuda":
        current_omni_platform.set_device(torch.device("cuda", rank))
    torch.distributed.init_process_group(
        backend=backend, init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    pp_group = GroupCoordinator([[0, 1]], local_rank=rank, torch_distributed_backend=backend)
    device = torch.device("cuda", rank) if device_kind == "cuda" else torch.device("cpu")
    spec = ARDiffusionNoisyKVSpec(
        num_layers=2, num_kv_heads=2, head_size=4, block_size=4, max_chunk_tokens=12, max_history_chunks=2
    )
    cache = NoisyKVCache(spec, dtype=torch.float32, device=device, layer_groups=1, max_batch_size=1)
    state = NoisyKVState(cache)
    state.bind_rank(rank, pp_group)
    plan = build_cell_plan(
        CellSchedule(
            chunks=3,
            num_denoise_steps=1,
            step_replicas=2,
            layer_groups=1,
            ordering=Ordering.LATEST_KV,
            kv_history_chunks=2,
        )
    )
    state.begin_request("A", plan, chunk_tokens=chunk_tokens)
    state.set_inflight((Inflight(req="A", t0=0, plan=plan),))
    transfers = [(slot, xfer) for slot in range(plan.num_slots) for xfer in plan.transfers(slot)]
    assert len(transfers) == 1
    slot, xfer = transfers[0]
    key = ("A", *xfer.version)  # (req,c,s,b)
    pool = cache.pool
    shape = (chunk_tokens, spec.num_kv_heads, spec.head_size)
    layer = key[3] % spec.num_layers
    if rank == xfer.src:
        source_slot = pool.alloc(key)
        for li in range(spec.num_layers):
            pool.k_pools[li].fill_(77)
            pool.v_pools[li].fill_(77)
        start = source_slot * spec.max_chunk_tokens
        expected_key = torch.arange(
            chunk_tokens * spec.num_kv_heads * spec.head_size, dtype=torch.float32, device=device
        ).reshape(shape)
        pool.k_pools[layer][start : start + chunk_tokens] = expected_key + layer
        pool.v_pools[layer][start : start + chunk_tokens] = expected_key + layer + 0.5
    else:
        for li in range(spec.num_layers):
            pool.k_pools[li].fill_(-1)
            pool.v_pools[li].fill_(-1)

    handles = state.exchange(slot)
    for handle in handles:
        handle.wait()
    expected_bytes = 2 * chunk_tokens * spec.num_kv_heads * spec.head_size * 4
    if mode not in ("immediate", "retain"):
        assert cache.transport.await_ready(frozenset()) == (1 if rank == xfer.dst else 0)
        torch.distributed.barrier()
        cache.transport.exchange((), rank=rank, pp_group=pp_group, chunk_tokens_by_request={"A": chunk_tokens})
        if mode == "discard":
            if rank == xfer.dst:
                state.evict(plan.last_use(rank)[xfer.version])
                assert not pool.has(key)
                assert key not in cache.transport._pending_recv
                assert cache.transport.bytes_received == expected_bytes
            torch.distributed.barrier()
            state.end_request("A")
            pp_group.destroy()
            torch.distributed.destroy_process_group()
            return
        assert mode == "delayed"
        assert cache.transport.await_ready(frozenset({key})) == 0
    else:
        state.await_ready(slot)

    if rank == xfer.src:
        assert state.bytes_sent == expected_bytes
    else:
        assert cache.transport.bytes_received == expected_bytes
        received_slot = pool.slot_of(key)
        start = received_slot * spec.max_chunk_tokens
        expected_key = torch.arange(
            chunk_tokens * spec.num_kv_heads * spec.head_size, dtype=torch.float32, device=device
        ).reshape(shape)
        torch.testing.assert_close(pool.k_pools[layer][start : start + chunk_tokens], expected_key + layer)
        torch.testing.assert_close(pool.v_pools[layer][start : start + chunk_tokens], expected_key + layer + 0.5)
        assert torch.all(pool.k_pools[layer][start + chunk_tokens : start + spec.max_chunk_tokens] == -1)
        assert torch.all(pool.v_pools[layer][start + chunk_tokens : start + spec.max_chunk_tokens] == -1)
    print(
        f"rank={rank} device={device_kind} chunk_tokens={chunk_tokens} "
        f"sent={state.bytes_sent} received={state.bytes_received}",
        flush=True,
    )
    torch.distributed.barrier()
    if mode == "retain":
        state.retain_history("A", [xfer.version])
        state.evict(plan.last_use(rank)[xfer.version])
        state.finish_request("A")
        assert pool.has(key)
        state.release_history("A")
        assert not pool.has(key)
    else:
        state.end_request("A")
    pp_group.destroy()
    torch.distributed.destroy_process_group()


# chunk_tokens={4,12}: 4 covers padding beyond the chunk; 12 covers full
# max_chunk_tokens. The mid value 8 repeated the same asserts.
@pytest.mark.parametrize("chunk_tokens", [4, 12])
@pytest.mark.parametrize("mode", ["immediate", "delayed"])
def test_noisy_kv_transfer_uses_valid_blocks(chunk_tokens: int, mode: str) -> None:
    torch.multiprocessing.spawn(
        _transfer_worker,
        args=(chunk_tokens, f"tcp://127.0.0.1:{get_open_port()}", "cpu", mode),
        nprocs=2,
    )


def test_unused_inbound_kv_finishes_before_page_reuse() -> None:
    torch.multiprocessing.spawn(
        _transfer_worker,
        args=(4, f"tcp://127.0.0.1:{get_open_port()}", "cpu", "discard"),
        nprocs=2,
    )


def test_noisy_kv_transfer_retains_history_after_completion() -> None:
    torch.multiprocessing.spawn(
        _transfer_worker,
        args=(4, f"tcp://127.0.0.1:{get_open_port()}", "cpu", "retain"),
        nprocs=2,
    )


def _sink_pipeline_worker(
    rank: int,
    steps: int,
    groups: int,
    chunks: int,
    init_method: str,
    history: int = 1,
    fixed_shape: bool = False,
    device_kind: str = "cpu",
    standalone: bool = False,
) -> None:
    from vllm_omni.diffusion.distributed.noisy_pipeline_parallel import noisy_pp_executor as cell_executor
    from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import (
        ARDiffusionCellContext,
        CellRunSpec,
        CellTopology,
        run_cell_pipeline,
    )

    world, blocks = steps * groups, 3
    backend = "nccl" if device_kind == "cuda" else "gloo"
    device = torch.device("cuda", rank) if device_kind == "cuda" else torch.device("cpu")
    if device_kind == "cuda":
        current_omni_platform.set_device(device)
    original_post = cell_executor._post_activations_ws
    fixed_recorder = _PostCallRecorder(original_post)
    cell_executor._post_activations_ws = fixed_recorder
    try:
        torch.distributed.init_process_group(
            backend, init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=90)
        )
        pp = GroupCoordinator([list(range(world))], local_rank=rank, torch_distributed_backend=backend)
        schedule = CellSchedule(
            chunks=chunks,
            num_denoise_steps=steps,
            step_replicas=steps,
            layer_groups=groups,
            ordering=Ordering.SAME_STEP,
            kv_history_chunks=history,
            blocks=blocks,
        )
        plan = build_cell_plan(schedule)
        spec = ARDiffusionNoisyKVSpec(
            num_layers=blocks,
            num_kv_heads=1,
            head_size=1,
            block_size=1,
            max_chunk_tokens=1,
            max_history_chunks=max(1, history),
            materialize_sink_key=standalone,
        )
        cache = NoisyKVCache(
            spec,
            dtype=torch.float32,
            device=device,
            layer_groups=groups,
            max_batch_size=1,
            step_replicas=steps,
        )
        state = NoisyKVState(cache)

        # Independent scalar forward reference: serial rollout, explicit clean
        # anchor, then same-step recent history. Communication never enters it.
        pages: dict[Cell, float] = {}
        inputs: dict[Cell, float] = {}
        outputs: dict[Cell, float] = {}
        latent: dict[int, float] = {}
        order = [(0, step, block) for step in range(steps + int(chunks > 1)) for block in range(blocks)]
        order += [
            (chunk, step, block) for chunk in range(1, chunks) for step in range(steps) for block in range(blocks)
        ]
        for chunk, step, block in order:
            if block == 0:
                value = float(chunk + 1) if step == 0 else latent[chunk]
            else:
                value = outputs[chunk, step, block - 1]
            inputs[chunk, step, block] = value
            sources = [(0, steps, block)] if chunk else []
            sources += [(c, step, block) for c in range(max(1, chunk - history), chunk)]
            pages[chunk, step, block] = value
            outputs[chunk, step, block] = value + sum(pages[x] for x in sources) * 0.01 + 0.1 * (block + 1)
            if block == blocks - 1 and step < steps:
                latent[chunk] = outputs[chunk, step, block] + 0.5
        adapter = _SinkAdapter(
            device=device,
            inputs=inputs,
            outputs=outputs,
            blocks=blocks,
            steps=steps,
            fixed_shape=fixed_shape,
        )
        ctx = ARDiffusionCellContext(
            spec=CellRunSpec(topology=CellTopology(steps, groups), rank=rank, pp_group=pp), kv=state
        )
        if standalone:
            from vllm_omni.diffusion.models.causvid_wan.pipeline_causvid_wan import CausVidWanPipeline

            state.set_sink_key_transform("A", lambda key: key + 3)

            bootstrap = build_same_step_bootstrap(schedule)
            assert bootstrap is not None
            ctx.enqueue("A", bootstrap.head, chunk_tokens=1)
            pipeline = CausVidWanPipeline.__new__(CausVidWanPipeline)
            pipeline._run_admitted_cells(ctx, {"A": adapter}, {"A": bootstrap})
        else:
            ctx.enqueue("A", plan, chunk_tokens=1)
            run_cell_pipeline(ctx=ctx, members={"A": adapter})
        assert state.resident_versions == 0
        assert bool(fixed_recorder.calls) == fixed_shape
        expected_clean = sum(
            cell is not None and cell[1] == steps for cell in (plan.task(t, rank) for t in range(plan.num_slots))
        )
        assert adapter.clean_calls == expected_clean
        totals = torch.tensor([state.bytes_sent, state.bytes_received], dtype=torch.int64, device=device)
        torch.distributed.all_reduce(totals)
        expected_bytes = sum(len(plan.transfers(t)) for t in range(plan.num_slots)) * 8
        assert totals.tolist() == [expected_bytes, expected_bytes]
        print(
            f"sink_pipeline rank={rank} device={device_kind} S={steps} G={groups} H={history} chunks={chunks} "
            f"fixed_calls={fixed_recorder.calls} clean_calls={adapter.clean_calls} kv_bytes={expected_bytes}",
            flush=True,
        )
        if rank == world - 1:
            assert len(adapter.completed) == chunks
            for chunk, value in adapter.completed.items():
                torch.testing.assert_close(value, torch.tensor([latent[chunk]], device=device), rtol=1e-5, atol=1e-5)
        if standalone:
            # The finishing rank normally publishes chunk zero to the bootstrap.
            # Let the real head complete but make the source latent unavailable.
            adapter.completed.clear()
            adapter.skip_completion = True
            state.set_sink_key_transform("A", lambda key: key + 3)
            ctx.enqueue("A", bootstrap.head, chunk_tokens=1)
            with pytest.raises(RuntimeError, match="Same-Step clean sink handoff failed"):
                pipeline._run_admitted_cells(ctx, {"A": adapter}, {"A": bootstrap})
            assert not ctx.pending and state.resident_versions == 0
            pp.barrier()
            _check_physis_sink_distribution(rank, pp)
        pp.destroy()
        torch.distributed.destroy_process_group()
    finally:
        cell_executor._post_activations_ws = original_post


# Ready-lane budget: Simple Test is 15 minutes. The uploader adds shards only
# when measured durations exceed that budget. Each Gloo spawn re-imports the
# stack (~30–60s wall). One scalar + one
# fixed-shape case here; the CUDA harness only varies chunks×history at
# fixed S=2,G=2 fixed-shape (no scalar NCCL twin).
@pytest.mark.parametrize("steps,groups,chunks", [(2, 1, 6)])
def test_same_step_sink_distributed_pipeline_matches_serial(steps, groups, chunks):
    torch.multiprocessing.spawn(
        _sink_pipeline_worker,
        args=(steps, groups, chunks, f"tcp://127.0.0.1:{get_open_port()}"),
        nprocs=steps * groups,
        join=True,
    )


@pytest.mark.parametrize("steps,groups,chunks,history", [(2, 2, 6, 1)])
def test_same_step_fixed_shape_activation_pipeline_matches_serial(steps, groups, chunks, history):
    torch.multiprocessing.spawn(
        _sink_pipeline_worker,
        args=(steps, groups, chunks, f"tcp://127.0.0.1:{get_open_port()}", history, True),
        nprocs=steps * groups,
        join=True,
    )


def test_standalone_same_step_sinks_across_layer_groups():
    torch.multiprocessing.spawn(
        _sink_pipeline_worker,
        args=(2, 2, 4, f"tcp://127.0.0.1:{get_open_port()}", 1, True, "cpu", True),
        nprocs=4,
        join=True,
    )


class _PhysisSinkTransformer(torch.nn.Module):
    def __init__(self, group: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.start_layer = 2 * group
        self.end_layer = self.start_layer + 2
        self.capture_sink: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None
        self.seen: list[int] = []
        self.fail_capture = False

    def prepare_cell(self, prompt):
        pass

    @staticmethod
    def embed(latent):
        return latent

    @staticmethod
    def seq_len_for_latent(shape):
        return shape[2]

    def block(self, index, hidden, **kwargs):
        self.seen.append(index)
        if self.fail_capture and index == self.start_layer + 1:
            raise RuntimeError("injected sink capture failure after the first layer")
        key = hidden.to(torch.float32).reshape(3, 1, 1)
        assert self.capture_sink is not None
        self.capture_sink(index, key, -key)
        return hidden + 1


def _check_physis_sink_distribution(rank, pp):
    from vllm_omni.diffusion.models.physis.wan.pipeline_physis_wan import PhysisWanPipeline

    world, groups = 4, 2
    pipeline = PhysisWanPipeline.__new__(PhysisWanPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pp_rank, pipeline.step_replicas, pipeline.layer_groups = rank, world // groups, groups
    group = rank % groups
    pipeline.transformer = _PhysisSinkTransformer(group)
    spec = ARDiffusionNoisyKVSpec(2, 1, 1, 1, 1, 2, max_external_sink_tokens=3)
    cache = NoisyKVCache(
        spec,
        dtype=torch.float32,
        device=torch.device("cpu"),
        layer_groups=groups,
        max_batch_size=2,
        step_replicas=2,
        layer_offset=2 * group,
    )
    state = NoisyKVState(cache)
    latent = torch.arange(3, dtype=torch.float32).reshape(1, 1, 3, 1, 1)
    pipeline._prepare_clean_sink("A", latent, pp=pp, kv=state)
    assert pipeline.transformer.seen == (list(range(2 * group, 2 * group + 2)) if rank >= groups else [])
    assert pipeline.transformer.capture_sink is None
    readers = (group, group + groups)
    source = readers[-1]
    # All ranks reject mismatched receiver geometry before posting a KV receive.
    with pytest.raises(ValueError, match="agree across pipeline ranks"):
        state.distribute_external_sink(
            "A", rank=rank, source=source, readers=readers, tokens=2 if rank == 0 else 3, pp_group=pp
        )
    plan = build_cell_plan(
        CellSchedule(
            chunks=1,
            num_denoise_steps=2,
            step_replicas=2,
            layer_groups=groups,
            ordering=Ordering.SAME_STEP,
            kv_history_chunks=1,
            blocks=4,
            same_step_external_sink=True,
        )
    )
    state.bind_rank(rank, pp)
    state.begin_request("A", plan, chunk_tokens=1)
    for block in range(2 * group, 2 * group + 2):
        task = (0, rank // groups, block)
        view = state.prepare((("A", task),))[0][0]
        assert view.external_sink is not None
        key, value = view.external_sink
        expected = latent.reshape(3, 1, 1) + block
        torch.testing.assert_close(key, expected)
        torch.testing.assert_close(value, -expected)
    state.finish_request("A")
    _check_physis_sink_failure(pipeline, state, plan, pp, latent)


def _check_physis_sink_failure(pipeline, state, plan, pp, latent):
    from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import (
        ARDiffusionCellContext,
        CellRunSpec,
        CellTopology,
    )
    from vllm_omni.diffusion.models.physis.wan.sampler import WAN21_1_3B
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    rank = pipeline.pp_rank
    cache = state.cache
    ctx = ARDiffusionCellContext(CellRunSpec(CellTopology(2, 2), rank=rank, pp_group=pp), state)
    pipeline._chunk_ctx = ctx
    pipeline.profile = WAN21_1_3B
    pipeline.latent_shape = (1, 1, 1, 1, 1)

    live = NoisyKVState(cache)
    live.bind_rank(rank, pp)
    page = latent.reshape(3, 1, 1) + 5
    block = pipeline.transformer.start_layer
    for index in range(block, pipeline.transformer.end_layer):
        live.store_external_sink("other", index, page, -page)
    live.begin_request("other", plan, chunk_tokens=1)
    cache.bind_session_structure("other", ("unrelated session",))
    cell = next(plan.task(slot, rank) for slot in range(plan.num_slots) if plan.task(slot, rank) is not None)
    live_view = live.prepare((("other", cell),))[0][0]
    live_view.key_pool[live_view.video_slots] = 17.0
    live_view.value_pool[live_view.video_slots] = -19.0

    for source in (2, 3):
        pipeline.transformer.fail_capture = rank == source
        request = OmniDiffusionRequest(
            prompt="x",
            request_id="request",
            sampling_params=OmniDiffusionSamplingParams(seed=0, extra_args={"session_id": "failed"}),
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pipeline, "_plan_for", lambda _: (plan, {}, 2))
            patch.setattr(pipeline, "_encode_prompt", lambda *_: torch.zeros(1, 1, 1))
            patch.setattr(pipeline, "_sink_forward", lambda x, *_, **__: torch.zeros_like(x))
            with pytest.raises(RuntimeError, match="capture failed on a pipeline rank") as error:
                pipeline.forward(request)
        if rank == source:
            assert "injected sink capture failure" in str(error.value.__cause__)
        assert pipeline.transformer.capture_sink is None
        assert not ctx.pending
        assert "failed" not in cache._external_sinks
        assert cache._active_states["other"] is live
        assert all(key[0] == "other" for key in cache.pool.keys)
        cache.bind_session_structure("other", ("unrelated session",))
        torch.testing.assert_close(live_view.key_pool[live_view.video_slots], torch.full((1, 1, 1), 17.0))
        torch.testing.assert_close(live_view.value_pool[live_view.video_slots], torch.full((1, 1, 1), -19.0))
        key, value = live_view.external_sink
        torch.testing.assert_close(key, page)
        torch.testing.assert_close(value, -page)
        print(f"rank {rank} exited capture failure at rank {source} with active session KV intact", flush=True)
        pp.barrier()
    live.end_request("other", retain=())
