# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real-weight AR routing on the Qwen3-Omni Thinker, on one or two CUDA devices."""

import asyncio

import pytest
from vllm.sampling_params import RequestOutputKind, SamplingParams

from tests.e2e.offline_inference.routed_experts_probe import assert_rank_routes
from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import AsyncOmniParams
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.omni,
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="Requires the CUDA Model Runner V2"),
]


def _engine_params(tp: int, capture: bool, *, graph: bool = False, asynchronous: bool = False):
    stage = {
        "tensor_parallel_size": tp,
        "devices": ",".join(map(str, range(tp))),
        "enforce_eager": not graph,
        "async_scheduling": asynchronous,
        "load_format": "auto",
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256 if graph else 64,
        "enable_chunked_prefill": True,
        "skip_mm_profiling": True,
        "kv_cache_memory_bytes": 1 << 30,
    }
    if capture:
        stage["worker_extension_cls"] = "tests.e2e.offline_inference.routed_experts_probe.RoutedExpertsProbe"
    if graph:
        stage["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "prefill_cudagraph_capture_token_sizes": [],
            "decode_cudagraph_capture_request_sizes": [1, 2, 4],
            "compile_mm_encoder": False,
            "cudagraph_mm_encoder": False,
        }
    return AsyncOmniParams(
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        deploy_config=get_deploy_config_path("qwen3_omni_moe_thinking.yaml"),
        extra_omni_kwargs={
            "stage_overrides": {"0": stage},
            "dtype": "bfloat16",
            "max_model_len": 512,
            "revision": "26291f793822fb6be9555850f06dfe95f2d7e695",
            "enable_return_routed_experts": capture,
        },
    )


def _cases(capture: bool):
    return [
        pytest.param(
            _engine_params(tp, capture),
            tp,
            id=f"tp{tp}",
            marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=tp),
        )
        for tp in (1, 2)
    ]


def _prompt(seed: int, length: int) -> list[int]:
    return [700 + seed * 11 + i % 53 for i in range(length)]


async def _generate(engine, key, prompt, n, *, start=0, on_partial=None):
    params = SamplingParams(
        temperature=0,
        seed=42,
        ignore_eos=True,
        max_tokens=n,
        routed_experts_prompt_start=start,
        output_kind=RequestOutputKind.FINAL_ONLY if on_partial is None else RequestOutputKind.CUMULATIVE,
    )

    async def collect():
        acted = False
        final = None
        async for update in engine.generate(
            prompt={"prompt_token_ids": prompt},
            request_id=key,
            sampling_params_list=[params],
            output_modalities=["text"],
        ):
            final = update
            if (
                on_partial
                and not acted
                and not update.finished
                and update.outputs
                and len(update.outputs[0].token_ids) >= 2
            ):
                acted = True
                await on_partial()
        assert final is not None and final.finished and not final.error
        assert on_partial is None or acted
        assert len(final.outputs) == 1
        if final.outputs[0].finish_reason != "abort":
            assert final.prompt_token_ids == prompt
        return final

    return await asyncio.wait_for(collect(), timeout=120)


async def _generate_batch(engine, specs, monkeypatch):
    [client] = engine.engine.stage_clients
    loop = asyncio.get_running_loop()
    confirmations: asyncio.Queue[tuple[str, bool]] = asyncio.Queue()
    add_request = client.add_request_async
    timeout = 20

    async def add_and_confirm(request):
        await add_request(request)
        # The status query follows ADD on the same EngineCore connection.
        # Its reply confirms that the paused core has processed the ADD.
        paused = await asyncio.wait_for(client.is_scheduler_paused_async(), timeout=timeout)
        request_id = request.external_req_id or request.request_id
        loop.call_soon_threadsafe(confirmations.put_nowait, (request_id, paused))

    tasks = []
    try:
        try:
            await engine._engine_core_rpc("pause_scheduler", args=("keep", False), stage_ids=[0], timeout=timeout)
            with monkeypatch.context() as patch:
                patch.setattr(client, "add_request_async", add_and_confirm)
                # Preserve submission order so the short request can vacate an earlier slot.
                for key, prompt, count in specs:
                    tasks.append(asyncio.create_task(_generate(engine, key, prompt, count)))
                    admitted_id, paused = await asyncio.wait_for(confirmations.get(), timeout=timeout)
                    state = engine.request_states.get(admitted_id)
                    assert state is not None and state.external_request_id == key, (
                        f"Expected stage admission for {key}, got {admitted_id}"
                    )
                    assert paused, "Thinker scheduler resumed before batch admission"
        finally:
            await engine._engine_core_rpc("resume_scheduler", stage_ids=[0], timeout=timeout)
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _observe(engine, tp, keys, operation):
    [ranks] = await engine.collective_rpc("start_routed_experts_trace", stage_ids=[0], args=(keys,), timeout=60)
    try:
        assert sorted(ranks) == list(range(tp))
        result = await operation()
    finally:
        [workers] = await engine.collective_rpc("finish_routed_experts_trace", stage_ids=[0], timeout=60)
    return result, workers


def _check(workers, tp, key, reply, n, **kwargs):
    [out] = reply.outputs
    assert out.finish_reason == "length" and len(out.token_ids) == n
    assert_rank_routes(
        workers,
        tp,
        key,
        reply.prompt_token_ids,
        out.token_ids,
        out.routed_experts,
        cached=reply.num_cached_tokens,
        **kwargs,
    )


@pytest.mark.parametrize("async_omni_runner,tp", _cases(False), indirect=["async_omni_runner"], scope="module")
async def test_routes_disabled(async_omni_runner, tp):
    engine = async_omni_runner.engine
    [config] = engine.engine.stage_vllm_configs
    assert config.parallel_config.tensor_parallel_size == tp and not config.aux_output_config.enabled
    assert config.load_config.load_format == "auto"
    for count in (1, 16):
        result = await _generate(engine, f"r3-off-{count}", _prompt(count, 15), count)
        [out] = result.outputs
        assert out.finish_reason == "length" and len(out.token_ids) == count and out.routed_experts is None


@pytest.mark.parametrize("async_omni_runner,tp", _cases(True), indirect=["async_omni_runner"], scope="module")
class TestRoutedExperts:
    async def test_chunked_prefill_and_cached_routes(self, async_omni_runner, tp):
        engine = async_omni_runner.engine
        [config] = engine.engine.stage_vllm_configs
        assert config.load_config.load_format == "auto"
        assert config.model_config.enforce_eager and not config.scheduler_config.async_scheduling
        assert config.parallel_config.tensor_parallel_size == tp and config.parallel_config.pipeline_parallel_size == 1
        assert not config.parallel_config.use_sequence_parallel_moe and config.cache_config.enable_prefix_caching
        assert config.aux_output_config.enable_return_routed_experts
        ids = _prompt(10, 157)
        cold, workers = await _observe(engine, tp, ["r3-cold"], lambda: _generate(engine, "r3-cold", ids, 1))
        _check(workers, tp, "r3-cold", cold, 1)
        assert cold.num_cached_tokens == 0 and all(len(w["steps"]) >= 3 for w in workers)
        cold_routes = cold.outputs[0].routed_experts

        for key, prompt, start, prefix_length in (
            ("r3-hot", ids, 0, len(ids)),
            ("r3-suffix", ids[:113] + _prompt(33, 44), 7, 113),
        ):
            reply, workers = await _observe(engine, tp, [key], lambda: _generate(engine, key, prompt, 16, start=start))
            assert 0 < reply.num_cached_tokens <= prefix_length
            _check(workers, tp, key, reply, 16, start=start, cold_routes=cold_routes)

        assert await engine.reset_prefix_cache()
        reply, workers = await _observe(engine, tp, ["r3-reset"], lambda: _generate(engine, "r3-reset", ids, 5))
        assert reply.num_cached_tokens == 0
        _check(workers, tp, "r3-reset", reply, 5)

    @pytest.mark.parametrize("width", [2, 4])
    async def test_interleaved_requests(self, async_omni_runner, tp, width, monkeypatch):
        engine = async_omni_runner.engine
        specs = [(f"r3-b{width}-{i}", _prompt(60 + 8 * width + i, 9 + i), 8 + 4 * i) for i in range(width)]
        replies, workers = await _observe(
            engine, tp, [s[0] for s in specs], lambda: _generate_batch(engine, specs, monkeypatch)
        )
        for worker in workers:
            assert max(map(len, worker["steps"])) == width
            slots: dict[str, set[int]] = {}
            for step in worker["steps"]:
                for slot, (key, *_) in enumerate(step):
                    slots.setdefault(key, set()).add(slot)
            assert any(len(taken) > 1 for taken in slots.values())
        for (key, _, n), reply in zip(specs, replies, strict=True):
            _check(workers, tp, key, reply, n)

    async def test_mid_decode_abort_and_reuse(self, async_omni_runner, tp):
        engine = async_omni_runner.engine
        key = "r3-reuse"
        partial = await _generate(engine, key, _prompt(92, 12), 128, on_partial=lambda: engine.abort(key, timeout=20))
        [out] = partial.outputs
        assert out.finish_reason == "abort" and 0 < len(out.token_ids) < 128
        reply, workers = await _observe(engine, tp, [key], lambda: _generate(engine, key, _prompt(95, 19), 6))
        _check(workers, tp, key, reply, 6)

    async def test_abort_before_first_forward(self, async_omni_runner, tp):
        engine = async_omni_runner.engine
        key = "r3-before-prefill"

        async def wait_for_admission():
            while not any(state.external_request_id == key for state in engine.request_states.values()):
                await asyncio.sleep(0.01)

        async def abort_queued():
            await engine._engine_core_rpc("pause_scheduler", args=("keep", False), stage_ids=[0], timeout=20)
            task = asyncio.create_task(_generate(engine, key, _prompt(88, 13), 128))
            try:
                try:
                    await asyncio.wait_for(wait_for_admission(), timeout=20)
                    await engine.abort(key, timeout=20)
                finally:
                    await engine._engine_core_rpc("resume_scheduler", stage_ids=[0], timeout=20)
                return await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        reply, workers = await _observe(engine, tp, [key], abort_queued)
        [out] = reply.outputs
        assert out.finish_reason == "abort" and not out.token_ids
        assert len(workers) == tp and all(not w["steps"] for w in workers)

    async def test_recomputed_prefix_is_emitted_once(self, async_omni_runner, tp):
        engine = async_omni_runner.engine

        async def preempt():
            assert await engine.reset_prefix_cache(reset_running_requests=True)

        key = "r3-preempt"
        reply, workers = await _observe(
            engine, tp, [key], lambda: _generate(engine, key, _prompt(101, 43), 32, on_partial=preempt)
        )
        _check(workers, tp, key, reply, 32, recomputed=True)


@pytest.mark.parametrize(
    "async_omni_runner,tp,graph,asynchronous",
    [
        pytest.param(
            _engine_params(tp, True, graph=graph, asynchronous=asynchronous),
            tp,
            graph,
            asynchronous,
            id=f"{mode}-tp{tp}",
            marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=tp),
        )
        for tp in (1, 2)
        for mode, graph, asynchronous in (
            ("eager-async", False, True),
            ("graph-async", True, True),
            ("graph-sync", True, False),
        )
    ],
    indirect=["async_omni_runner"],
    scope="module",
)
async def test_routes_across_decode_modes(async_omni_runner, tp, graph, asynchronous, monkeypatch):
    engine = async_omni_runner.engine
    [config] = engine.engine.stage_vllm_configs
    assert config.load_config.load_format == "auto"
    assert config.model_config.enforce_eager is (not graph)
    assert config.scheduler_config.async_scheduling is asynchronous
    specs = [(f"r3-mode-{i}", _prompt(130 + i, 10 + i), count) for i, count in enumerate((16, 12, 8, 4))]
    replies, workers = await _observe(
        engine, tp, [s[0] for s in specs], lambda: _generate_batch(engine, specs, monkeypatch)
    )
    for (key, _, n), reply in zip(specs, replies, strict=True):
        _check(workers, tp, key, reply, n)
    for worker in workers:
        replay_sizes = worker["full_replay_sizes"]
        assert len(replay_sizes) == len(worker["is_prefill"]) == len(worker["steps"])
        if graph:
            assert not all(worker["is_prefill"])
            assert all(size is not None for size, prefill in zip(replay_sizes, worker["is_prefill"]) if not prefill)
        replayed = {size for size in replay_sizes if size is not None}
        assert replayed == ({1, 2, 4} if graph else set())
