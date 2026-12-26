# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model Runner V2 binding of the omni prefix cache."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, VllmConfig
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, ActiveKVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu_worker import Worker as GPUWorker

import vllm_omni.worker.prefix_cache as prefix_cache
from tests.worker.test_omni_ar_model_runner import _async_output
from vllm_omni.core.prefix_cache import BlockLedgerGroupView
from vllm_omni.core.prefix_cache.interface import ModelCachePolicy, OmniPrefixCacheUnmatchError, PrefixCacheConfig
from vllm_omni.core.prefix_cache.manager import OmniPrefixCacheManager
from vllm_omni.distributed.kv_transfer.mooncake.connector import OmniMooncakeStoreConnector
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker.prefix_cache import PrefixCacheRewrite

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakePrefixCache:
    """Merged rows: each rewritten request gets ``prefix[req_id]``."""

    def __init__(self, rewrite_ids=(), *, prefix=None, fail=False):
        self.rewrite_ids = frozenset(rewrite_ids)
        self.prefix = prefix or {}
        self.fail = fail
        self.consumed: list[tuple[str, int]] = []

    def step_rewrite_req_ids(self, step_id):
        return self.rewrite_ids

    def materialize(self, step_id, req_ids, *, include_uncached=True):
        assert include_uncached is False
        self.consumed.append(("materialize", step_id))
        if self.fail:
            raise RuntimeError("materialize failed")
        hidden = {r: self.prefix[r]["hidden"] for r in req_ids}
        mm = {"codes.audio": {r: self.prefix[r]["codes.audio"] for r in req_ids}}
        return SimpleNamespace(hidden_states=hidden, mm_outputs=mm)

    def discard_step(self, step_id):
        self.consumed.append(("discard", step_id))


@pytest.mark.parametrize("opted_in", [False, True])
def test_policy_is_native_kv_only_unless_model_opts_in(opted_in):
    runner = object.__new__(OmniGPUModelRunner)
    runner._snapshot_prefix_cache_model_policy(SimpleNamespace(supports_prefix_cache_outputs=opted_in))
    assert runner._omni_cache_policy.native_kv_cache_only is (not opted_in)
    assert runner._omni_cache_policy.needs_full_hidden_states is opted_in


def test_output_cache_legacy_opt_in_and_explicit_opt_out():
    class LegacyModel:
        supports_mrv2_prefix_cache_outputs = True

    class NativeOnlyModel(LegacyModel):
        supports_prefix_cache_outputs = False

    class DisabledModel(LegacyModel):
        supports_prefix_cache_outputs = None

    class CanonicalOptInBase:
        supports_prefix_cache_outputs = True

    class LegacyOptOutChild(CanonicalOptInBase):
        supports_mrv2_prefix_cache_outputs = False

    class CanonicalOptOutBase:
        supports_prefix_cache_outputs = False

    class LegacyOptInChild(CanonicalOptOutBase):
        supports_mrv2_prefix_cache_outputs = True

    assert ModelCachePolicy.for_stage(DisabledModel()).native_kv_cache_only
    assert ModelCachePolicy.for_stage(object()).native_kv_cache_only
    assert ModelCachePolicy.for_stage(LegacyModel()).needs_full_hidden_states
    assert ModelCachePolicy.for_stage(NativeOnlyModel()).native_kv_cache_only
    assert ModelCachePolicy.for_stage(LegacyOptOutChild()).native_kv_cache_only
    assert not ModelCachePolicy.for_stage(LegacyOptOutChild()).needs_full_hidden_states
    assert not ModelCachePolicy.for_stage(LegacyOptInChild()).native_kv_cache_only
    assert ModelCachePolicy.for_stage(LegacyOptInChild()).needs_full_hidden_states


def test_shutdown_releases_cache_after_runner_resources(monkeypatch):
    calls = []
    runner = object.__new__(OmniGPUModelRunner)
    runner._omni_data_plane = SimpleNamespace(close=lambda: calls.append("plane"))
    runner._shutdown_omni_prefix_cache = lambda: calls.append("prefix_cache")
    monkeypatch.setattr(GPUModelRunner, "shutdown", lambda self: calls.append("upstream"))
    runner.shutdown()
    assert calls == ["plane", "prefix_cache", "upstream"]


def _init_runner(monkeypatch, cfg, *, block_sizes=(16,), dcp_size=1, concurrent=2):
    runner = object.__new__(OmniGPUModelRunner)
    for name in ("kv_cache_config", "cache_config", "scheduler_config", "model_config"):
        setattr(runner, name, SimpleNamespace())
    runner.is_pooling_model = False
    runner.vllm_config = SimpleNamespace(max_concurrent_batches=concurrent, speculative_config=None)
    runner.block_tables = SimpleNamespace(block_sizes=list(block_sizes))
    runner.dcp_size = dcp_size
    runner._shutdown_omni_prefix_cache = MagicMock()
    runner._build_omni_prefix_cache = MagicMock()
    monkeypatch.setattr(prefix_cache, "stage_prefix_cache_config", MagicMock(return_value=cfg))
    return runner


def test_init_builds_cache_with_async_depth(monkeypatch):
    runner = _init_runner(monkeypatch, PrefixCacheConfig(num_blocks=8, block_size=16), concurrent=3)
    runner._init_omni_prefix_cache(is_profiling=False)
    runner._shutdown_omni_prefix_cache.assert_called_once()
    runner._build_omni_prefix_cache.assert_called_once()
    assert runner._build_omni_prefix_cache.call_args.args[0].staging_depth == 7

    runner = _init_runner(monkeypatch, PrefixCacheConfig(num_blocks=8, block_size=16))
    runner._init_omni_prefix_cache(is_profiling=True)
    runner._build_omni_prefix_cache.assert_not_called()

    runner = _init_runner(monkeypatch, None)
    runner._init_omni_prefix_cache(is_profiling=False)
    runner._build_omni_prefix_cache.assert_not_called()


@pytest.mark.parametrize("extensible", [False, True])
def test_mooncake_promotion_binds_after_native_connector_activation(monkeypatch, extensible):
    runner = _init_runner(monkeypatch, PrefixCacheConfig(num_blocks=8, block_size=16))
    runner.vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OmniMooncakeStoreConnector",
            kv_connector_module_path="vllm_omni.distributed.kv_transfer.mooncake.connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
        ),
    )
    runner.cache_config = CacheConfig(enable_prefix_caching=True, enable_extensible_kv_cache=extensible)
    runner._omni_cache_policy = ModelCachePolicy(needs_full_hidden_states=True)
    runner.omni_prefix_cache = MagicMock(spec=OmniPrefixCacheManager)
    runner.omni_prefix_cache.num_blocks = 8
    connector = MagicMock(spec=OmniMooncakeStoreConnector)
    active = ActiveKVConnector.__new__(ActiveKVConnector)
    active.kv_connector = connector

    runner.kv_connector = NO_OP_KV_CONNECTOR if extensible else active
    runner._init_omni_prefix_cache(is_profiling=False)

    if extensible:
        connector.set_prefix_cache_promoter.assert_not_called()
        worker = GPUARWorker.__new__(GPUARWorker)
        worker.vllm_config = runner.vllm_config
        worker.model_runner = runner

        def activate_native(worker, num_blocks):
            assert num_blocks == 8
            connector.set_prefix_cache_promoter.assert_not_called()
            worker.model_runner.kv_connector = active

        monkeypatch.setattr(GPUWorker, "extend_kv_cache", activate_native)
        worker.extend_kv_cache(8)

    connector.set_prefix_cache_promoter.assert_called_once()
    assert runner._omni_cache_policy.needs_full_hidden_states is False


def test_mooncake_kv_extension_beyond_local_pool_fails_before_commit(monkeypatch):
    worker = GPUARWorker.__new__(GPUARWorker)
    worker.vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OmniMooncakeStoreConnector",
            kv_connector_module_path="vllm_omni.distributed.kv_transfer.mooncake.connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
        ),
    )
    worker.model_runner = SimpleNamespace(omni_prefix_cache=SimpleNamespace(num_blocks=8))
    extend = MagicMock()
    monkeypatch.setattr(GPUWorker, "extend_kv_cache", extend)
    with pytest.raises(ValueError, match="local prefix pool has 8"):
        worker.extend_kv_cache(9)
    extend.assert_not_called()


@pytest.mark.parametrize(
    ("block_sizes", "dcp_size", "match"), [((32,), 1, "does not match"), ((16,), 2, "decode context")]
)
def test_init_refuses_unmirrored_layouts(monkeypatch, block_sizes, dcp_size, match):
    cfg = PrefixCacheConfig(num_blocks=8, block_size=16)
    runner = _init_runner(monkeypatch, cfg, block_sizes=block_sizes, dcp_size=dcp_size)
    with pytest.raises(OmniPrefixCacheUnmatchError, match=match):
        runner._init_omni_prefix_cache(is_profiling=False)
    runner._build_omni_prefix_cache.assert_not_called()


@pytest.mark.parametrize(
    ("rewrite_ids", "output_type", "written_in_sample", "kept"),
    [
        ({"b"}, "latent", False, True),
        (set(), "latent", False, False),
        ({"b"}, "text", False, False),
        ({"b"}, "latent", True, False),
    ],
)
def test_save_keeps_step_only_for_rewrites(monkeypatch, rewrite_ids, output_type, written_in_sample, kept):
    from vllm.distributed import parallel_state

    tp_group = MagicMock(return_value=SimpleNamespace(is_first_rank=True))
    monkeypatch.setattr(parallel_state, "get_tp_group", tp_group)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.omni_prefix_cache = cache = _FakePrefixCache(rewrite_ids)
    runner._prefix_cache_group_view = view = MagicMock()
    runner._omni_cache_policy = ModelCachePolicy(
        needs_full_hidden_states=not written_in_sample, mm_outputs_written_in_sample=written_in_sample
    )
    runner.vllm_config = SimpleNamespace(model_config=SimpleNamespace(engine_output_type=output_type))
    runner._prefix_cache_save_step = MagicMock(return_value=9)
    batch = SimpleNamespace(req_ids=["a", "b", "pad"], num_reqs=2, num_tokens=3, num_tokens_after_padding=4)

    rewrite = runner._prefix_cache_save_outputs(batch, torch.zeros(4, 2), {})

    assert [c.args[0] for c in view.bind.call_args_list] == [batch, None]
    assert runner._prefix_cache_save_step.call_args.kwargs == {"num_tokens_unpadded": 3, "num_tokens_padded": 4}
    if kept:
        assert rewrite.rows == ((1, "b"),) and cache.consumed == []
    else:
        assert rewrite is None and cache.consumed == [("discard", 9)]
        tp_group.assert_not_called()


def test_save_is_a_noop_without_cache():
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner._prefix_cache_save_step = MagicMock()
    assert runner._prefix_cache_save_outputs(SimpleNamespace(), torch.zeros(1), None) is None
    runner._prefix_cache_save_step.assert_not_called()


def test_finalizer_without_rewrite_is_the_base_finalizer():
    base = MagicMock()
    assert OmniARModelRunner._prefix_cache_output_finalizer(None, base, mergeable=False) is base


def test_finalizer_refuses_model_owned_outputs():
    cache = _FakePrefixCache({"hit"})
    with pytest.raises(OmniPrefixCacheUnmatchError, match="model-owned"):
        OmniARModelRunner._prefix_cache_output_finalizer(PrefixCacheRewrite(cache, 2, ()), None, mergeable=False)
    assert cache.consumed == [("discard", 2)]


def _two_request_output(monkeypatch, finalize_output, *, async_chunk):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 1, 3]),
        num_scheduled_tokens=np.array([1, 2]),
        num_tokens_after_padding=3,
    )
    return _async_output(
        req_ids=["hit", "miss"],
        sampler_output=SamplerOutput(torch.tensor([[1], [2]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])),
        num_sampled_tokens=torch.tensor([1, 1]),
        text_hidden=torch.arange(6, dtype=torch.float32).reshape(3, 2),
        multimodal_outputs={"codes": {"audio": torch.arange(3).reshape(3, 1)}},
        input_batch=batch,
        async_chunk=async_chunk,
        finalize_output=finalize_output,
    )


@pytest.mark.parametrize("async_chunk", [False, True])
def test_rewrite_replaces_only_rewritten_payloads_before_publication(monkeypatch, async_chunk):
    merged = {"hidden": torch.full((4, 2), 7.0), "codes.audio": torch.full((4, 1), 9)}
    cache = _FakePrefixCache({"hit"}, prefix={"hit": merged})
    published = []

    def publish(output):
        published.append([dict(p) for p in output.inter_stage_outputs])
        return output

    finalize = OmniARModelRunner._prefix_cache_output_finalizer(
        PrefixCacheRewrite(cache, 5, ((0, "hit"),)), publish, mergeable=True
    )
    result = _two_request_output(monkeypatch, finalize, async_chunk=async_chunk).get_output()

    [(hit, miss)] = published
    assert torch.equal(hit["codes.audio"], merged["codes.audio"])
    assert torch.equal(miss["codes.audio"], torch.tensor([[1], [2]]))
    if async_chunk:
        assert "hidden" not in hit
    else:
        assert torch.equal(hit["hidden"], merged["hidden"])
        assert torch.equal(miss["hidden"], torch.tensor([[2.0, 3.0], [4.0, 5.0]]))
        assert torch.equal(result.multimodal_outputs[0]["codes.audio"], merged["codes.audio"])
    assert cache.consumed == [("materialize", 5)]


def test_rewrite_consumes_step_once_even_when_materialize_fails(monkeypatch):
    cache = _FakePrefixCache({"hit"}, fail=True)
    rewrite = PrefixCacheRewrite(cache, 3, ((0, "hit"),))
    finalize = OmniARModelRunner._prefix_cache_output_finalizer(rewrite, None, mergeable=True)
    with pytest.raises(RuntimeError, match="materialize failed"):
        _two_request_output(monkeypatch, finalize, async_chunk=False).get_output()
    with pytest.raises(RuntimeError, match="already consumed"):
        rewrite.discard()
    assert cache.consumed == [("materialize", 3)]


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize(
    "backend",
    [
        "mp",
        "mp_class",
        "external_launcher",
        "external_launcher_async",
        "external_launcher_qualname",
        "ray",
        "mp_kv",
        "mp_ec",
    ],
)
def test_tp_output_consumption_recycles_staging_slots(monkeypatch, caplog, tp_rank, backend):
    """Exercise vLLM 0.33's reply gate and local-output consumers on CPU."""
    from vllm.distributed import parallel_state
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
    from vllm.v1.executor.uniproc_executor import ExecutorWithExternalLauncher

    from tests.core.test_prefix_cache_block_ledger import input_batch, sched_output
    from vllm_omni.core.prefix_cache.adapter import PrefixCacheSchedulerAdapter
    from vllm_omni.core.prefix_cache.manager import OmniPrefixCacheManager

    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(is_first_rank=tp_rank == 0))
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    executor_backend = backend
    worker_cls = WorkerProc
    if backend == "ray":
        pytest.importorskip("ray")
        from vllm.v1.executor.ray_executor_v2 import RayWorkerProc

        worker_cls = RayWorkerProc
    elif backend == "mp_class":
        executor_backend = MultiprocExecutor
    elif backend == "external_launcher_qualname":
        executor_backend = "vllm.v1.executor.uniproc_executor.ExecutorWithExternalLauncher"
    elif backend.startswith("mp_"):
        executor_backend = "mp"
    elif backend == "external_launcher_async":
        # A class-valued backend must follow the same contract as its alias.
        executor_backend = ExecutorWithExternalLauncher
    cfg = PrefixCacheConfig(num_blocks=8, block_size=4, staging_depth=2, staging_claim_timeout_s=0)
    cache = OmniPrefixCacheManager(cfg, eager=True)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.omni_prefix_cache = cache
    runner.is_pooling_model = False
    runner._prefix_cache_adapter = PrefixCacheSchedulerAdapter(track_requests=True)
    runner._prefix_cache_group_view = BlockLedgerGroupView(runner._prefix_cache_adapter, 4)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(engine_output_type="latent"),
        parallel_config=SimpleNamespace(distributed_executor_backend=executor_backend),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=False) if backend == "mp_kv" else None,
        ec_transfer_config=SimpleNamespace() if backend == "mp_ec" else None,
    )
    outputs = []
    errors = []

    def sample_tokens(req_id, computed):
        runner._prefix_cache_step_begin(
            sched_output(new=[(req_id, computed, [0, 1])], scheduled={req_id: 8 - computed})
        )
        batch = input_batch([(req_id, computed, 8 - computed)])
        batch.num_tokens = batch.num_tokens_after_padding = 8 - computed
        batch.query_start_loc_np = np.array([0, batch.num_tokens])
        hidden = torch.arange(computed, 8, dtype=torch.float32).reshape(-1, 1)
        rewrite = runner._prefix_cache_save_outputs(batch, hidden, {})
        finalize = runner._prefix_cache_output_finalizer(rewrite, None, mergeable=True)
        return _async_output(req_ids=[req_id], text_hidden=hidden, input_batch=batch, finalize_output=finalize)

    def handle_output(output, call_id=0):
        if isinstance(output, Exception):
            errors.append(output)
        else:
            outputs.append(output.get_output())

    worker = worker_cls.__new__(worker_cls)
    worker.rank = tp_rank
    worker.worker = SimpleNamespace(sample_tokens=sample_tokens)
    worker.handle_output = handle_output
    all_ranks_consume = backend not in ("mp", "mp_class", "ray")
    if backend.startswith("external_launcher"):
        executor = ExecutorWithExternalLauncher.__new__(ExecutorWithExternalLauncher)
        executor.driver_worker = worker.worker
    try:
        # Seed full rows, then repeatedly reuse the first block. Drive the real
        # executor reply gate, rather than consuming every returned rewrite.
        for index in range(8):
            req_id = f"request-{index}"
            args = (req_id, 0 if index == 0 else 4)
            if backend.startswith("external_launcher"):
                non_block = backend.endswith("_async")
                result = executor.collective_rpc("sample_tokens", args=args, single_value=True, non_block=non_block)
                outputs.append(result.result() if non_block else result)
            else:
                # Connector aggregation requests replies from every rank.
                output_rank = None if all_ranks_consume else 0
                # Upstream's RPC request tuple leads with the call id.
                worker._execute_worker_rpc((index, "sample_tokens", args, {}, output_rank))
            runner._prefix_cache_step_begin(sched_output(finished=[req_id]))
            # A bounded final count alone would miss contexts held between hits.
            assert not cache._step_ctxs
            assert not any(cache._controller._staging_pool._busy)
        assert not errors
        # Non-replying workers log RPC exceptions instead of returning them.
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)
        assert not cache._step_ctxs
        assert cache._controller.in_flight_tasks() == 0
        assert not any(cache._controller._staging_pool._busy)
        assert len(outputs) == (8 if tp_rank == 0 or all_ranks_consume else 0)
        for output in outputs:
            assert torch.equal(output.inter_stage_outputs[0]["hidden"], torch.arange(8).reshape(-1, 1))
    finally:
        cache.shutdown()
