# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace

import pytest

from vllm_omni.worker.ngram_adapter import (
    add_ngram_single_token_graphs,
    allow_ascend_scheduler_ngram,
    is_thinker_ngram,
    scheduler_ngram_factory,
    use_scheduler_ngram,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def thinker_config():
    return SimpleNamespace(
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(
            use_v2_model_runner=True,
            model_stage="llm",
            architecture="MiniCPMO45OmniForConditionalGeneration",
        ),
        speculative_config=SimpleNamespace(method="ngram"),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=None,
    )


def test_ascend_mrv2_thinker_uses_scheduler_drafts(thinker_config):
    fallback = object()
    factory = scheduler_ngram_factory(lambda *_: fallback)
    speculator = factory(thinker_config, object())

    assert speculator is not fallback
    assert speculator.draft_logits is None
    assert speculator.propose(dummy_run=True) is None
    assert speculator.add_request(0, object()) is None
    assert speculator.reset_state() is None
    assert speculator.shutdown() is None

    thinker_config.model_config.model_stage = "talker"
    assert factory(thinker_config, object()) is fallback


def test_ascend_mrv2_thinker_rejects_async_ngram(thinker_config):
    thinker_config.scheduler_config.async_scheduling = True
    with pytest.raises(ValueError, match="async_scheduling: false"):
        use_scheduler_ngram(thinker_config)


def test_ascend_mrv2_thinker_rejects_ngram_gpu(thinker_config):
    thinker_config.speculative_config.method = "ngram_gpu"

    with pytest.raises(ValueError, match="ngram_gpu is unsupported on Ascend MRv2"):
        use_scheduler_ngram(thinker_config)


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
@pytest.mark.parametrize("model_stage", ["llm", "tts"])
def test_ngram_duplex_guard_is_thinker_only_on_both_platforms(thinker_config, device_type, model_stage):
    thinker_config.device_config.device_type = device_type
    thinker_config.model_config.model_stage = model_stage

    assert is_thinker_ngram(thinker_config) is (model_stage == "llm")
    assert use_scheduler_ngram(thinker_config) is (model_stage == "llm" and device_type == "npu")


def _ngram_graph_manager(monkeypatch, thinker_config, missing_size=None):
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils

    monkeypatch.setattr(cudagraph_utils, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    monkeypatch.setattr(cudagraph_utils.current_platform, "get_global_graph_pool", lambda: None)
    thinker_config.scheduler_config.max_num_seqs = 8
    thinker_config.parallel_config.tensor_parallel_size = 1
    thinker_config.model_config.max_model_len = 40960
    thinker_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
    thinker_config.uniform_decode_query_len = 8
    thinker_config.compilation_config = SimpleNamespace(
        prefill_cudagraph_capture_token_sizes=[],
        decode_cudagraph_capture_request_sizes=[n for n in range(1, 9) if n != missing_size],
        max_cudagraph_capture_size=64,
        max_decode_cudagraph_capture_tokens=64,
        use_breakable_cudagraph=False,
    )
    return cudagraph_utils.CudaGraphManager(
        thinker_config, torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, {1: 1, 8: 8}
    )


def test_ngram_single_token_graphs_preserve_verification(monkeypatch, thinker_config):
    """Exercise native MRv2 request padding and dispatch without capturing on device."""
    from vllm.config import CUDAGraphMode

    manager = _ngram_graph_manager(monkeypatch, thinker_config)
    captures = manager._capture_descs[CUDAGraphMode.FULL]
    original = set(captures)
    assert len(original) == 9
    assert add_ngram_single_token_graphs(manager)
    assert not add_ngram_single_token_graphs(manager)
    assert len(captures) == 12
    assert original.issubset(captures)
    assert [d.num_tokens for d in captures] == sorted((d.num_tokens for d in captures), reverse=True)

    manager._graphs_captured = True
    for rows, padded in enumerate((1, 2, 4, 4, 8, 8, 8, 8), start=1):
        plain = manager.dispatch(rows, rows, 1, 0)
        assert plain in captures
        assert (plain.num_reqs, plain.num_tokens, plain.uniform_token_count) == (padded, padded, 1)
        verify = manager.dispatch(rows, rows * 8, 8, 0)
        assert verify in original
        assert (verify.num_reqs, verify.num_tokens, verify.uniform_token_count) == (rows, rows * 8, 8)
    assert manager.dispatch(8, 8, 1, 0) != manager.dispatch(1, 8, 8, 0)
    assert manager.dispatch(2, 4, None, 0).cg_mode == CUDAGraphMode.NONE
    assert manager.dispatch(9, 9, 1, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    ("enabled", "backends", "missing_size", "dynamic", "has_helper", "extends"),
    [
        pytest.param(True, ("fa3",), None, False, True, True, id="fa3"),
        pytest.param(True, ("fa3",), None, False, False, False, id="missing-capture-helper"),
        pytest.param(False, ("fa3",), None, False, True, False, id="disabled"),
        pytest.param(True, ("fia",), None, False, True, False, id="non-fa3"),
        pytest.param(True, ("fa3", "fia"), None, False, True, False, id="mixed"),
        pytest.param(True, ("fa3",), 4, False, True, False, id="missing-b4"),
        pytest.param(True, ("fa3",), 8, False, True, False, id="missing-b8"),
        pytest.param(True, ("fa3",), None, True, True, False, id="dynamic"),
    ],
)
def test_npu_ngram_graphs_at_kv_init(
    monkeypatch, thinker_config, enabled, backends, missing_size, dynamic, has_helper, extends
):
    pytest.importorskip("vllm_ascend")
    from vllm.config import CUDAGraphMode
    from vllm_ascend.worker.v2 import aclgraph_utils

    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner, NPUOmniV2RunnerMixin

    manager = _ngram_graph_manager(monkeypatch, thinker_config, missing_size)
    original = list(manager._capture_descs[CUDAGraphMode.FULL])
    tables = {key: list(table) for key, table in manager._decode_descs.items()}
    limits = manager.decode_max_reqs.copy()

    def collect_sizes(descs):
        return sorted({desc.num_tokens for group in descs.values() for desc in group})

    helper = "collect_sorted_captured_token_sizes"
    if has_helper:
        if not hasattr(aclgraph_utils, helper):
            monkeypatch.setattr(aclgraph_utils, helper, collect_sizes, raising=False)
        manager.capture_sizes = collect_sizes(manager._capture_descs)
    else:
        monkeypatch.delattr(aclgraph_utils, helper, raising=False)

    names = {
        "fa3": ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend"),
        "fia": ("vllm_ascend.attention.fa_v1", "AscendFlashAttentionBackend"),
    }

    def native_init(self, kv_cache_config):
        self.attn_groups = []
        for name in backends:
            backend = SimpleNamespace(full_cls_name=lambda key=name: names[key])
            self.attn_groups.append([SimpleNamespace(backend=backend)])
        self.cudagraph_manager = manager

    monkeypatch.setattr(NPUOmniV2RunnerMixin, "initialize_kv_cache", native_init)
    runner = object.__new__(NPUOmniARModelRunner)
    monkeypatch.setattr(runner, "_init_omni_prefix_cache", lambda *, is_profiling: None)
    thinker_config.additional_config = {"ngram_single_token_graphs": enabled}
    thinker_config.speculative_config.uses_dynamic_speculative_decoding = lambda: dynamic
    runner.vllm_config = thinker_config
    runner._scheduler_ngram = use_scheduler_ngram(thinker_config)
    runner.num_speculative_steps = 7
    runner.speculative_config = thinker_config.speculative_config
    runner.initialize_kv_cache(None)

    captures = manager._capture_descs[CUDAGraphMode.FULL]
    if has_helper:
        assert manager.capture_sizes == sorted({d.num_tokens for d in captures})
    else:
        assert not hasattr(manager, "capture_sizes")
    if extends:
        assert len(captures) == len(original) + 3
        assert set(original).issubset(captures)
        assert manager._decode_descs[8, 0, 1] == tables[8, 0, 1]
        assert [d.num_reqs for d in manager._decode_descs[1, 0, 1][1:]] == [1, 2, 4, 4, 8, 8, 8, 8]
        assert manager.decode_max_reqs[1] == 8
    else:
        assert captures == original
        assert manager._decode_descs == tables
        assert manager.decode_max_reqs == limits


def test_cuda_ngram_keeps_worker_owned_proposals(thinker_config):
    thinker_config.device_config.device_type = "cuda"
    worker_speculator = object()
    assert scheduler_ngram_factory(lambda *_: worker_speculator)(thinker_config) is worker_speculator


@pytest.mark.parametrize("has_blacklist", [False, True])
def test_ascend_ngram_accepts_versions_with_or_without_v1_fallback(monkeypatch, thinker_config, has_blacklist):
    ascend = ModuleType("vllm_ascend")
    mrv2_utils = ModuleType("vllm_ascend.mrv2_utils")
    monkeypatch.setattr(ascend, "mrv2_utils", mrv2_utils, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_ascend", ascend)
    if has_blacklist:
        monkeypatch.setattr(
            mrv2_utils, "_v2_blacklist", lambda _: ["ngram speculative decoding", "other reason"], raising=False
        )

    allow_ascend_scheduler_ngram()

    if has_blacklist:
        assert mrv2_utils._v2_blacklist(thinker_config) == ["other reason"]
        thinker_config.model_config.model_stage = "tts"
        assert mrv2_utils._v2_blacklist(thinker_config) == ["ngram speculative decoding", "other reason"]
    else:
        assert not hasattr(mrv2_utils, "_v2_blacklist")
