# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 startup registration of the seeded-sampling Triton kernels."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_omni.worker import gpu_ar_worker, sampler_warmup
from vllm_omni.worker.base import OmniGPUWorkerBase
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.sampler_warmup import register_top_k_top_p_warmup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SAMPLER_MODULE = "vllm.v1.sample.ops.topk_topp_sampler"


class _FakeKernel:
    pass


@pytest.fixture
def fake_kernels(monkeypatch):
    kernels = [_FakeKernel(), _FakeKernel()]
    module = ModuleType(_SAMPLER_MODULE)

    def register_top_k_top_p_warmups():
        for kernel in kernels:
            JitWarmupRegistry.register(kernel)

    module.register_top_k_top_p_warmups = register_top_k_top_p_warmups  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _SAMPLER_MODULE, module)
    monkeypatch.setattr("vllm.triton_utils.HAS_TRITON", True)
    monkeypatch.setattr(sampler_warmup.current_platform, "is_cuda", lambda: True)
    return kernels


def _worker(*, is_last_pp_rank=True, is_pooling_model=False):
    return SimpleNamespace(
        model_runner=SimpleNamespace(
            jit_warmup_registry=JitWarmupRegistry(vllm_config=None),
            is_last_pp_rank=is_last_pp_rank,
            is_pooling_model=is_pooling_model,
        ),
    )


def test_registers_kernels_with_v2_runner_registry(fake_kernels):
    worker = _worker()

    assert register_top_k_top_p_warmup(worker) is True
    assert len(worker.model_runner.jit_warmup_registry) == len(fake_kernels)


@pytest.mark.parametrize(
    "kwargs",
    [{"is_last_pp_rank": False}, {"is_pooling_model": True}],
    ids=["non-last-pp-rank", "pooling-model"],
)
def test_skips_runners_that_never_sample_with_mrv2(fake_kernels, kwargs):
    worker = _worker(**kwargs)

    assert register_top_k_top_p_warmup(worker) is False
    assert len(worker.model_runner.jit_warmup_registry) == 0


def test_skips_non_cuda_platforms(fake_kernels, monkeypatch):
    monkeypatch.setattr(sampler_warmup.current_platform, "is_cuda", lambda: False)
    worker = _worker()

    assert register_top_k_top_p_warmup(worker) is False
    assert len(worker.model_runner.jit_warmup_registry) == 0


def test_missing_upstream_helper_skips_warmup_instead_of_failing(fake_kernels, monkeypatch):
    monkeypatch.setitem(sys.modules, _SAMPLER_MODULE, ModuleType(_SAMPLER_MODULE))
    worker = _worker()

    assert register_top_k_top_p_warmup(worker) is False
    assert len(worker.model_runner.jit_warmup_registry) == 0


def test_changed_upstream_helper_signature_skips_warmup_instead_of_failing(fake_kernels, monkeypatch):
    def register_top_k_top_p_warmups(max_num_seqs):
        raise AssertionError("unreachable")

    module = ModuleType(_SAMPLER_MODULE)
    module.register_top_k_top_p_warmups = register_top_k_top_p_warmups  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _SAMPLER_MODULE, module)
    worker = _worker()

    assert register_top_k_top_p_warmup(worker) is False
    assert len(worker.model_runner.jit_warmup_registry) == 0


def test_ar_worker_registers_sampler_warmup_before_upstream_kernel_warmup(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_REPLICA_ID", raising=False)
    calls = []
    monkeypatch.setattr(gpu_ar_worker, "warm_up_moe_prefill_kernels", lambda worker: calls.append("moe_prefill"))
    monkeypatch.setattr(
        gpu_ar_worker, "warm_up_triton_attention_prefill", lambda worker: calls.append("triton_attention")
    )
    monkeypatch.setattr(gpu_ar_worker, "register_top_k_top_p_warmup", lambda worker: calls.append("sampler"))
    monkeypatch.setattr(OmniGPUWorkerBase, "compile_or_warm_up_model", lambda self: calls.append("upstream"))

    GPUARWorker.compile_or_warm_up_model(object.__new__(GPUARWorker))

    assert calls == ["moe_prefill", "triton_attention", "sampler", "upstream"]


@pytest.mark.parametrize(
    ("replica_id", "override", "expected_index"),
    [
        pytest.param(None, None, None, id="no-omni-replica"),
        pytest.param("0", None, None, id="primary"),
        pytest.param("1", None, 1, id="secondary"),
        pytest.param("3", None, 3, id="higher-ordinal"),
        pytest.param("1", ("device_config", "device_type", "musa"), None, id="non-cuda"),
        pytest.param("1", ("model_config", "model_stage", "thinker"), None, id="another-model"),
        pytest.param("1", ("model_config", "stage_id", 1), None, id="another-stage"),
        pytest.param("1", ("model_config", "engine_output_type", "latent"), None, id="separate-decoder"),
        pytest.param("1", ("model_config", "final_output", False), None, id="nonfinal-stage"),
        pytest.param("1", ("parallel_config", "distributed_executor_backend", "mp"), None, id="parallel-executor"),
        pytest.param("1", ("parallel_config", "world_size", 2), None, id="partitioned-model"),
        pytest.param("1", ("parallel_config", "data_parallel_size", 2), None, id="upstream-dp"),
    ],
)
def test_fused_qwen3_tts_replica_uses_its_ordinal_seed_after_warmup(monkeypatch, replica_id, override, expected_index):
    if replica_id is None:
        monkeypatch.delenv("VLLM_OMNI_REPLICA_ID", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", replica_id)
    worker = object.__new__(GPUARWorker)
    worker.device_config = SimpleNamespace(device_type="cuda")
    worker.model_config = SimpleNamespace(
        model_stage="qwen3_tts", stage_id=0, engine_output_type="audio", final_output=True, seed=17
    )
    worker.parallel_config = SimpleNamespace(distributed_executor_backend="uni", world_size=1, data_parallel_size=1)
    if override is not None:
        config, field, value = override
        setattr(getattr(worker, config), field, value)

    calls: list[str | tuple[int, int]] = []
    compilation_times = object()

    def upstream_warmup(_worker):
        calls.append("warmup")
        return compilation_times

    def set_random_seed(seed, *, data_parallel_index):
        calls.append((seed, data_parallel_index))

    monkeypatch.setattr(gpu_ar_worker, "warm_up_moe_prefill_kernels", lambda _worker: None)
    monkeypatch.setattr(gpu_ar_worker, "warm_up_triton_attention_prefill", lambda _worker: None)
    monkeypatch.setattr(gpu_ar_worker, "register_top_k_top_p_warmup", lambda _worker: None)
    monkeypatch.setattr(OmniGPUWorkerBase, "compile_or_warm_up_model", upstream_warmup)
    monkeypatch.setattr(gpu_ar_worker, "set_random_seed", set_random_seed)

    assert worker.compile_or_warm_up_model() is compilation_times
    assert worker.model_config.seed == 17
    expected: list[str | tuple[int, int]] = ["warmup"]
    if expected_index is not None:
        expected.append((17, expected_index))
    assert calls == expected
